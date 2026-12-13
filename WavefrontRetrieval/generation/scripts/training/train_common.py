"""Shared training loop and dataset construction for every model reported in the paper.

Each Train_*.py script only defines its configuration (dataset, model, loss, epochs, output
directory) and calls `run`. Behaviour is that of the original per-script loops:

* normalisation (--norm): 'fixed' divides every intensity by INPUT_SCALE = 1e24 (as used for the
  models in the paper); 'dataset_max' divides by the maximum intensity over the training split.
  The same factor normalises the network input and both intensities in the PIL, and is
  recorded in metrics.json ('norm', 'input_scale') for evaluation;
* optimiser is Adam at a constant learning rate of 1e-4 (no scheduler was active);
* no early stopping was active: training runs for n_epochs or until the job is stopped;
* after every validation pass the current weights are saved to modelfinal.pth (the
  weights used for evaluation) and the lowest-validation-loss weights to model.pth;
* metrics.json records the split indices and the summed per-batch losses per epoch.
"""
import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import scipy.ndimage
import torch
from torchvision import transforms

sys.path.insert(0, '../pytorch/')
sys.path.insert(0, '../pytorch/models/')
import utils                       # noqa: E402  (pytorch/utils.py: set_logger)
import dataset as ds_              # noqa: E402
import Noise_adder as na           # noqa: E402

INPUT_SCALE = 1e24                 # 'fixed' intensity normalisation
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
SPLIT = [0.9, 0.1]


class ResizePhase:
    """Nearest-neighbour resample of the stored phase map to 256 x 256."""
    def __call__(self, sample):
        phase = scipy.ndimage.zoom(sample['phase'], 256 / np.shape(sample['phase'])[0], order=0)
        return {'phase': phase, 'image': sample['image']}


def build_dataset(data_dir, size):
    return ds_.psf_dataset(root_dir=data_dir, size=size,
                           transform=transforms.Compose([ds_.Normalize(), ds_.ToTensor(), ResizePhase()]))


def parse_args(data_dir, size, model_dir, n_epochs):
    """Command-line overrides; defaults are the configuration of the model reported in the paper."""
    p = argparse.ArgumentParser()
    p.add_argument('--norm', choices=['fixed', 'dataset_max'], default='fixed')
    p.add_argument('--data-dir', default=data_dir)
    p.add_argument('--size', type=int, default=size)
    p.add_argument('--model-dir', default=model_dir)
    p.add_argument('--epochs', type=int, default=n_epochs)
    return p.parse_known_args()[0]


def dataset_max(dataset, indices):
    """Maximum stored intensity over the given samples."""
    return max(float(dataset[i]['image'][1].max()) for i in indices)


def pil_step(make_criterion):
    """Physics-informed loss. make_criterion(scale) builds the PIL with scale_val = sqrt(scale)."""
    def build(scale):
        criterion = make_criterion(scale)
        def step(model, inputs, phase_true, noise_dicts):
            phase_estimation = model(inputs / scale)
            return criterion(phase_estimation.squeeze(1), inputs, noise_dicts=noise_dicts)
        return step
    return build


def phase_step(criterion):
    """Direct supervision of the phase map."""
    def build(scale):
        def step(model, inputs, phase_true, noise_dicts):
            return criterion(model(inputs / scale), phase_true.unsqueeze(1))
        return step
    return build


def train(model, dataset, build_step, model_dir, data_dir, n_epochs, criterion_name,
          random_seed=None, noise=False, norm='fixed'):
    os.makedirs(model_dir, exist_ok=True)
    utils.set_logger(os.path.join(model_dir, 'logs.log'))

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loaders = {}
    loaders['train'], loaders['val'], train_indices, val_indices = ds_.splitDataLoader(
        dataset, split=SPLIT, batch_size=BATCH_SIZE, random_seed=random_seed, return_ind=True)
    scale = INPUT_SCALE if norm == 'fixed' else dataset_max(dataset, train_indices)
    step = build_step(scale)

    metrics_path = os.path.join(model_dir, 'metrics.json')
    metrics = {
        'model': model_dir, 'optimizer': 'Adam', 'criterion': criterion_name,
        'dataset_size': len(dataset), 'train_size': len(train_indices), 'test_size': len(val_indices),
        'n_epoch': n_epochs, 'epochs_completed': 0, 'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE, 'noise': noise, 'norm': norm, 'input_scale': scale,
        'train_indices': train_indices, 'val_indices': val_indices, 'data_dir': data_dir,
        'train_loss': [], 'val_loss': [],
    }
    if noise:
        noise_ranges = na.noise_range()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    since = time.time()
    best_loss = None

    for epoch in range(n_epochs):
        epoch_time = time.time()
        add_noise = noise and epoch % 2 == 0        # noise was applied on alternate epochs
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()
            epoch_loss = 0.0
            for sample in loaders[phase]:
                inputs = sample['image'][:, 1:, :, :].to(device)
                phase_true = sample['phase'].to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.set_grad_enabled(phase == 'train'):
                    noise_dicts = None
                    if add_noise:
                        noise_dicts = [na.generate_values(noise_ranges) for _ in range(inputs.shape[0])]
                        inputs = na.add_noise_batch(inputs, noise_dicts)
                    loss = step(model, inputs, phase_true, noise_dicts)
                    epoch_loss += abs(loss.item())
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
            metrics[phase + '_loss'].append(epoch_loss)

            if phase == 'val':
                torch.save(model.to('cpu').state_dict(), os.path.join(model_dir, 'modelfinal.pth'))
                if best_loss is None or epoch_loss < best_loss:
                    best_loss = epoch_loss
                    torch.save(model.to('cpu').state_dict(), os.path.join(model_dir, 'model.pth'))
                model.to(device)
                metrics['epochs_completed'] = epoch + 1
                with open(metrics_path, 'w') as f:
                    json.dump(metrics, f, indent=4)
        logging.info('[%i/%i] train %.6e val %.6e  %.1f s' % (epoch + 1, n_epochs, metrics['train_loss'][-1],
                                                           metrics['val_loss'][-1], time.time() - epoch_time))

    metrics['time'] = time.time() - since
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logging.info('All epochs completed in %.0f s' % metrics['time'])
