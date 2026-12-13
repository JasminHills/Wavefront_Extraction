"""Evaluation helpers: loading models/data, propagating predicted phases, metrics and plots."""
import json
import os
import re
from pathlib import Path

import scipy.ndimage

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.io import imread
from skimage.metrics import structural_similarity
from skimage.transform import resize
from torchvision import transforms
from mpl_toolkits.axes_grid1 import make_axes_locatable

import real_metrics as mets
import torchLASY_V4
from dataset import psf_dataset, Normalize, ToTensor

def plot_six_pairs(predicted, real, cbar=False, shared_scale=False, nm=''):
    """
    Plot 6 pairs of Predicted / Real images in a 3 x 4 grid.
    Each predicted image is directly beside its corresponding real image.
    """

    if len(predicted) != 6 or len(real) != 6:
        raise ValueError("predicted and real must each contain exactly 6 images.")

    fig, axes = plt.subplots(2, 6, figsize=(20, 12))
    axes = axes.flatten()

    if shared_scale:
        all_images = predicted + real
        vmin = min(np.min(img) for img in all_images)
        vmax = max(np.max(img) for img in all_images)
    else:
        vmin = vmax = None

    for i in range(6):
        ax_pred = axes[2 * i]
        ax_real = axes[2 * i + 1]

        im_pred = ax_pred.imshow(
            predicted[i],
            extent=[-500, 500, -500, 500],
            vmin=vmin,
            vmax=vmax
        )
        ax_pred.axis("off")

        im_real = ax_real.imshow(
            real[i],
            extent=[-500, 500, -500, 500],
            vmin=vmin,
            vmax=vmax
        )
        ax_real.axis("off")

        if cbar:
            fig.colorbar(im_pred, ax=ax_pred, fraction=0.046, pad=0.04)
            fig.colorbar(im_real, ax=ax_real, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("bigfig"+nm+".svg", bbox_inches="tight")
    plt.show()

def plot_five_pairs(predicted, real, cbar=False, shared_scale=False):
    """
    Plot 5 pairs of Predicted / Real images.

    Parameters
    ----------
    predicted : list
        List of 5 predicted images.
    real : list
        List of 5 real images.
    cbar : bool
        Whether to show colorbars.
    shared_scale : bool
        If True, use the same color limits for all 10 images.
    """

    if len(predicted) != 5 or len(real) != 5:
        raise ValueError("predicted and real must each contain exactly 5 images.")

    fig, axes = plt.subplots(5, 2, figsize=(10, 22))

    if shared_scale:
        all_images = predicted + real
        vmin = min(np.min(img) for img in all_images)
        vmax = max(np.max(img) for img in all_images)
    else:
        vmin = vmax = None

    for i in range(5):

        im_pred = axes[i, 0].imshow(
            predicted[i],
            extent=[-500, 500, -500, 500],
            vmin=vmin,
            vmax=vmax
        )
        axes[i, 0].axis("off")

        im_real = axes[i, 1].imshow(
            real[i],
            extent=[-500, 500, -500, 500],
            vmin=vmin,
            vmax=vmax
        )
        axes[i, 1].axis("off")

        if i == 0:
            axes[i, 0].set_title("Predicted", fontsize=14)
            axes[i, 1].set_title("Real", fontsize=14)

        if cbar:
            fig.colorbar(im_pred, ax=axes[i, 0], fraction=0.046, pad=0.04)
            fig.colorbar(im_real, ax=axes[i, 1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig('bigfig.svg', bbox_inches='tight')
    plt.show()

def mean_residual_absolute(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    residuals = y_true - y_pred
    return np.mean(residuals, axis=0)

def mean_absolute_residual(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    residuals = np.abs(y_true - y_pred)
    return np.mean(residuals, axis=0)

def mean_residual_relative(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    residuals = (y_true - y_pred) / (y_true + eps)
    return np.mean(residuals, axis=0)

def mean_residual_normalized(y_true, y_pred, alpha=0.01):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    peaks = np.max(y_true, axis=(1, 2), keepdims=True)

    residuals = (
        (y_true - y_pred)
        / (y_true + alpha * peaks)
    )

    return np.mean(residuals, axis=0)

def mean_residual_log(y_true, y_pred, alpha=0.01):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    peaks = np.max(y_true, axis=(1, 2), keepdims=True)
    eps = alpha * peaks

    residuals = (
        np.log(y_true + eps)
        - np.log(y_pred + eps)
    )

    return np.mean(residuals, axis=0)

def mean_absolute_normalized_residual(y_true, y_pred, alpha=0.01):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    peaks = np.max(y_true, axis=(1, 2), keepdims=True)

    residuals = (
        np.abs(y_true - y_pred)
        / (y_true + alpha * peaks)
    )

    return np.mean(residuals, axis=0)

def mean_residual_peak_normalized(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    peaks = np.max(y_true, axis=(1, 2), keepdims=True)

    residuals = (y_true - y_pred) / peaks

    return np.mean(residuals, axis=0)

def normalized_residual_maps(truth, predictions, plot=True):
    """
    Calculate normalized residual maps for a set of images/PSFs.

    Residual is defined as:

        residual = (truth - prediction) / total_truth_flux

    Parameters
    ----------
    truth : np.ndarray
        Ground-truth images with shape (N, H, W).

    predictions : np.ndarray
        CNN predictions with shape (N, H, W).

    plot : bool, optional
        If True, plot the resulting residual maps.

    Returns
    -------
    mean_residual : np.ndarray
        Mean signed normalized residual.

    mean_abs_residual : np.ndarray
        Mean absolute normalized residual.

    rms_residual : np.ndarray
        RMS normalized residual.
    """

    truth = np.asarray(truth)
    predictions = np.asarray(predictions)

    if truth.shape != predictions.shape:
        raise ValueError(
            f"Shape mismatch: truth={truth.shape}, "
            f"predictions={predictions.shape}"
        )

    if truth.ndim != 3:
        raise ValueError(
            "Expected arrays with shape (N, H, W)"
        )

    residuals = truth - predictions

    total_flux = np.sum(truth, axis=(1, 2))

    eps = 1e-12
    safe_flux = np.where(
        np.abs(total_flux) > eps,
        total_flux,
        eps
    )

    normalized_residuals = (
        residuals / safe_flux[:, None, None]
    )

    mean_residual = np.mean(
        normalized_residuals,
        axis=0
    )

    mean_abs_residual = np.mean(
        np.abs(normalized_residuals),
        axis=0
    )

    rms_residual = np.sqrt(
        np.mean(normalized_residuals**2, axis=0)
    )

    return mean_residual, mean_abs_residual, rms_residual


class resize_(object):
    def __call__(self, sample):
        phase, image = sample['phase'], sample['image']
        phase = scipy.ndimage.zoom(phase, 256/np.shape(phase)[0], order=0)
        return {'phase': phase, 'image': image}

def plot_twoer(out_intensity, image, cbar=False):

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    ims=[]
    ims.append(axes[0].imshow(out_intensity, extent=[-500, 500, -500, 500]))
    axes[0].axis("off")

    ims.append(axes[1].imshow(image,extent=[-500, 500, -500, 500]))
    axes[1].axis("off")
    vmin = min(np.min(im.get_array()) for im in ims)
    vmax = max(np.max(im.get_array()) for im in ims)
    if cbar==True:
        for i in range(len(axes)):
            fig.colorbar(ims[i], ax=axes[i])
            ims[i].set_clim(vmin, vmax)

    plt.tight_layout()
    plt.show()


def plot_threer_t(out_intensity, image, residual, cbar=False):

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    vmin = min(np.min(out_intensity), np.min(image))
    vmax = max(np.max(out_intensity), np.max(image))

    fig.subplots_adjust(wspace=0.25)

    ims = []

    ims.append(
        axes[0].imshow(
            out_intensity,
            extent=[-500, 500, -500, 500],
        )
    )
    axes[0].axis("off")

    ims.append(
        axes[1].imshow(
            image,
            extent=[-500, 500, -500, 500],
        )
    )
    axes[1].axis("off")

    ims.append(
        axes[2].imshow(
            residual,
            extent=[-500, 500, -500, 500]
        )
    )
    axes[2].axis("off")

    if cbar:
        for ax, im in zip(axes, ims):

            divider = make_axes_locatable(ax)
            cax = divider.append_axes(
                "right",
                size="5%",
                pad=0.1
            )

            cb = fig.colorbar(im, cax=cax)

            cb.set_label(
                "Intensity ($10^{22} $Wm$^{2}$)",
                size=14
            )

            cb.ax.tick_params(labelsize=14)

    plt.tight_layout(w_pad=2.0)
    plt.show()


def normalize_to(batch, min_batch, max_batch, min_val=0.0, max_val=1.0, val=1.0, eps=1e-8):
        if batch.ndim == 3:
            batch = batch.unsqueeze(1)  # [B, 1, H, W]

        normed = (batch - min_batch) / (max_batch - min_batch + eps)

        normed = normed * (max_val - min_val) + min_val

        return normed

def get_data(data_dir):
    len1=len(os.listdir(data_dir))
    dataset_size = len1
    dataset = psf_dataset(root_dir = data_dir,
                          size = dataset_size,
                          transform = transforms.Compose([Normalize(), ToTensor(), resize_()]))
    return dataset


def match_mean_std(source, reference, eps=1e-8):
    source = np.asarray(source, dtype=float)
    reference = np.asarray(reference, dtype=float)

    matched = (
        (source - source.mean())
        / (source.std() + eps)
        * reference.std()
        + reference.mean()
    )

    return matched


def plot_threer(out_intensity, image, image3, cbar=False, nm='null'):

    label = 'Intensity (A.U.)'

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    images = [out_intensity, image, image3]
    ims = []

    vmin = min(np.nanmin(img) for img in images)
    vmax = max(np.nanmax(img) for img in images)
    c=0
    for ax, img in zip(axes, images):
        c+=1
        print(c)
        if c==5:
            im = ax.imshow(
            img,
            extent=[-500, 500, -500, 500],
        )
        else:
            im = ax.imshow(
                img,
                extent=[-500, 500, -500, 500],
            )
        ims.append(im)
        ax.axis("off")

        if cbar:
            divider = make_axes_locatable(ax)
            cax = divider.append_axes(
                "right",
                size="5%",
                pad=0.08
            )

            cb = fig.colorbar(im, cax=cax)

            if c==10:
                cb.set_label('Phase Amplitude ($\\mu$m)', fontsize=14)
            else:
                cb.set_label(label, fontsize=14)

            cb.ax.tick_params(labelsize=14)

    plt.tight_layout()
    plt.savefig('real_with_res'+str(nm)+'.svg', bbox_inches='tight')
    plt.show()

import numpy as np

def remove_low_order(phase, pupil_radius, center=None):
    """
    Remove piston, tip, tilt, and defocus from a circular pupil.

    Parameters
    ----------
    phase : 2D ndarray
        Wavefront/phase map.

    pupil_radius : float
        Pupil radius in pixels.

    center : (x, y), optional
        Pupil centre in pixel coordinates.
        Defaults to the centre of the array.

    Returns
    -------
    corrected : 2D ndarray
        Phase with piston, tip, tilt, and defocus removed
        inside the pupil. Outside the pupil is unchanged.

    removed : 2D ndarray
        Fitted low-order wavefront that was removed.
        Zero outside the pupil.

    coeffs : dict
        Fitted coefficients for piston, tip, tilt, and defocus.

    pupil : 2D bool ndarray
        Circular pupil mask.
    """

    phase = np.asarray(phase, dtype=float)

    if phase.ndim != 2:
        raise ValueError("phase must be a 2D array")

    if pupil_radius <= 0:
        raise ValueError("pupil_radius must be positive")

    ny, nx = phase.shape

    if center is None:
        cx = (nx - 1) / 2
        cy = (ny - 1) / 2
    else:
        cx, cy = center

    yy, xx = np.indices(phase.shape)

    x = (xx - cx) / pupil_radius
    y = (yy - cy) / pupil_radius

    rho2 = x**2 + y**2

    pupil = rho2 <= 1.0

    valid = pupil & np.isfinite(phase)

    Z_piston = np.ones_like(phase)

    Z_tip = x

    Z_tilt = y

    Z_defocus = 2.0 * rho2 - 1.0

    A = np.column_stack([
        Z_piston[valid],
        Z_tip[valid],
        Z_tilt[valid],
        Z_defocus[valid]
    ])

    c, *_ = np.linalg.lstsq(
        A,
        phase[valid],
        rcond=None
    )

    piston_coeff = c[0]
    tip_coeff = c[1]
    tilt_coeff = c[2]
    defocus_coeff = c[3]

    removed = np.zeros_like(phase)

    removed[pupil] = (
        piston_coeff * Z_piston[pupil]
        + tip_coeff * Z_tip[pupil]
        + tilt_coeff * Z_tilt[pupil]
        + defocus_coeff * Z_defocus[pupil]
    )

    corrected = phase.copy()
    corrected[pupil] -= removed[pupil]

    coeffs = {
        "piston": piston_coeff,
        "tip": tip_coeff,
        "tilt": tilt_coeff,
        "defocus": defocus_coeff
    }

    return corrected, removed, coeffs, pupil

import numpy as np

def remove_defocus(phase, pupil_radius, center=None):
    """
    Remove Zernike defocus from a circular pupil.

    Parameters
    ----------
    phase : 2D ndarray
        Wavefront/phase map.

    pupil_radius : float
        Pupil radius in pixels.

    center : (x, y), optional
        Pupil centre in pixel coordinates.
        Defaults to the centre of the array.

    Returns
    -------
    corrected : 2D ndarray
        Phase with defocus removed inside the pupil.
        Outside the pupil is unchanged.

    defocus : 2D ndarray
        Fitted Zernike defocus map. Zero outside pupil.

    defocus_coeff : float
        Coefficient of Zernike defocus, in the same units
        as `phase`.

    pupil : 2D bool ndarray
        Circular pupil mask.
    """

    phase = np.asarray(phase, dtype=float)
    ny, nx = phase.shape

    if center is None:
        cx = (nx - 1) / 2
        cy = (ny - 1) / 2
    else:
        cx, cy = center

    yy, xx = np.indices(phase.shape)

    x = (xx - cx) / pupil_radius
    y = (yy - cy) / pupil_radius

    rho2 = x**2 + y**2

    pupil = rho2 <= 1.0
    valid = pupil & np.isfinite(phase)

    Z_piston = np.ones_like(phase)

    Z_tip  = x
    Z_tilt = y

    Z_defocus = 2.0 * rho2 - 1.0

    A = np.column_stack([
        Z_piston[valid],
        Z_tip[valid],
        Z_tilt[valid],
        Z_defocus[valid]
    ])

    coeffs, *_ = np.linalg.lstsq(
        A,
        phase[valid],
        rcond=None
    )

    piston_coeff, tip_coeff, tilt_coeff, defocus_coeff = coeffs

    defocus = np.zeros_like(phase)

    defocus[pupil] = (
        defocus_coeff * Z_defocus[pupil]
    )

    corrected = phase.copy()
    corrected[pupil] -= defocus[pupil]

    return corrected, defocus, defocus_coeff, pupil

def wavefront_rms(wavefront, radius=None, center=None):
    """
    Calculate RMS wavefront error.

    Parameters
    ----------
    wavefront : 2D numpy array
        Wavefront/OPD array.
    radius : float, optional
        Circular pupil radius in pixels.
        If None, the whole valid array is used.
    center : tuple (x, y), optional
        Centre of circular pupil in pixels.
        If None, defaults to centre of array.

    Returns
    -------
    rms : float
        RMS wavefront error, in the same units as wavefront.
    """

    W = np.asarray(wavefront, dtype=float)

    mask = np.isfinite(W)

    if radius is not None:

        ny, nx = W.shape

        if center is None:
            cx = (nx - 1) / 2
            cy = (ny - 1) / 2
        else:
            cx, cy = center

        y, x = np.indices(W.shape)

        pupil = (x - cx)**2 + (y - cy)**2 <= radius**2

        mask &= pupil

    values = W[mask]

    if values.size == 0:
        raise ValueError("No valid wavefront points found.")

    values = values - np.mean(values)

    rms = np.sqrt(np.mean(values**2))

    return rms


def model_load(model, model_dir):
    state_dict = torch.load(model_dir, map_location='cpu')
    model.load_state_dict(state_dict)
    return model


def apply_circular_mask(phase, radius, fill_value=0, centre=None):
    """
    Apply a circular mask to a 2D phase image.

    Parameters
    ----------
    phase : np.ndarray
        2D phase image.

    radius : float
        Radius of the mask in pixels.

    fill_value : float, optional
        Value assigned outside the mask. Default is 0.

    centre : tuple, optional
        (x, y) centre of the mask in pixels.
        If None, the centre of the image is used.

    Returns
    -------
    masked_phase : np.ndarray
        Phase image with values outside the radius masked.

    mask : np.ndarray
        Boolean circular mask.
    """

    ny, nx = phase.shape

    if centre is None:
        cx = (nx - 1) / 2
        cy = (ny - 1) / 2
    else:
        cx, cy = centre

    y, x = np.ogrid[:ny, :nx]

    r = np.sqrt((x - cx)**2 + (y - cy)**2)

    mask = r <= radius

    masked_phase = np.where(mask, phase, fill_value)

    return masked_phase, mask


def mse(pred_int_, int_):
    pred_int_ = np.asarray(pred_int_, dtype=np.float64)
    int_ = np.asarray(int_, dtype=np.float64)
    return np.mean((pred_int_ - int_) ** 2)

def SSIM(pred_int_, real_int):
    pred_int_ = np.asarray(pred_int_, dtype=np.float64)
    int_ = np.asarray(real_int, dtype=np.float64)
    return structural_similarity(
        pred_int_,
        int_,
        data_range=int_.max() - int_.min()
    )

def resize_image(image, size=(256, 256)):
    return resize(
        image,
        size,
        anti_aliasing=True,
        preserve_range=True
    ).astype(image.dtype)


def get_ids(directory):

    directory = Path(directory)

    pattern = re.compile(r"^Shot(\d+)\.tif$")

    shot_numbers = []

    for file in directory.iterdir():
        if not file.is_file():
            continue

        match = pattern.match(file.name)

        if match:
            shot_number = int(match.group(1))
            shot_numbers.append(shot_number)

    return shot_numbers if shot_numbers else None

def load_real(path):
    new_p=path #path.split('/')[0]+'/'+path.split('/')[1]+'/'
    ids=get_ids(new_p)
    ims=[]
    for i in sorted(ids):
        im=imread(new_p+'Shot'+str(i)+'.tif')

        ims.append(im) #torch.as_tensor(rec_im))
    return ims


# ----------------------------------------------------------------------------------------------
# Normalisation, propagation and metrics (9 mm geometry)
#
# Two normalisation modes, chosen per model at training time (metrics.json 'norm', 'input_scale'):
#   'fixed'       simulated intensities / 1e24; experimental images / 2000, crop, resize
#   'dataset_max' simulated intensities / max of the training set; experimental images
#                 cropped, resized, corner background subtracted, / max of the experimental set
# ----------------------------------------------------------------------------------------------

FIXED_SIM_SCALE = 1e24
FIXED_REAL_SCALE = 2000
WAVELENGTH_UM = 0.8
_PIL = None


def propagator(phase):
    """Predicted phase (radians, 256 x 256) -> focal amplitude |E| on the 2000 x 2000 grid (9 mm)."""
    global _PIL
    if _PIL is None:
        _PIL = torchLASY_V4.PhysicsInformedLoss(9, device="cpu")
    return _PIL.forward_no_loss(torch.from_numpy(phase))


def load_mod_info(model_dir):
    with open(model_dir + '/metrics.json') as f:
        file = json.load(f)
    return file['data_dir'], file['train_indices'], file['val_indices']


def load_norm(model_dir):
    """(norm, input_scale) recorded at training time; models trained before this option are 'fixed'."""
    with open(model_dir + '/metrics.json') as f:
        file = json.load(f)
    return file.get('norm', 'fixed'), file.get('input_scale', FIXED_SIM_SCALE)


def rms_wfe_um(phase_rad, region='full', radius=60):
    """Piston-removed RMS wavefront error in um of a phase map in radians.

    region='full'   : over the whole 256 x 256 map
    region='radius' : inside a circle of `radius` pixels about the map centre
    """
    wf = np.asarray(phase_rad, dtype=float) * WAVELENGTH_UM / (2 * np.pi)
    return wavefront_rms(wf, radius=radius if region == 'radius' else None)


# --- simulated data ---------------------------------------------------------------------------

def preprocess(model, sample, scale=FIXED_SIM_SCALE, return_phse=False):
    """Normalised (predicted intensity on the propagation grid, input intensity 256 x 256)."""
    inputs = sample['image'] / scale
    in_int = inputs[1:, :, :]
    output = model(in_int.unsqueeze(1))
    phase = output[0].detach().squeeze(0).to('cpu').numpy()
    pred = propagator(phase).squeeze(0).numpy() ** 2 / scale
    real = inputs[1:, :, :].squeeze(0).numpy()
    if return_phse:
        return pred, real, phase
    return pred, real


def get_metrics(model, sample, scale=FIXED_SIM_SCALE):
    """(SSIM, MSE) between normalised predicted and true intensity, compared directly."""
    pred_big, real = preprocess(model, sample, scale)
    pred = resize_image(pred_big)
    return SSIM(pred, real), mse(pred, real)


def get_all(model, dataset, indices, scale=FIXED_SIM_SCALE):
    out = {'MSE': [], 'SSIM': []}
    for i in indices:
        ssim_, mse_ = get_metrics(model, dataset[i], scale)
        out['MSE'].append(mse_)
        out['SSIM'].append(ssim_)
    return out


def do_entire(model_dir, model, train_rat=0.1, val_rat=0.1):
    data_dir, train_indices, val_indices = load_mod_info(model_dir)
    _, scale = load_norm(model_dir)
    dataset = get_data(data_dir)
    return {'trains': get_all(model, dataset, train_indices[:int(len(train_indices) * train_rat)], scale),
            'vals': get_all(model, dataset, val_indices[:int(len(val_indices) * val_rat)], scale)}


# --- experimental data ------------------------------------------------------------------------

def prep_real(r, norm='fixed', cut=50, real_max=None, corner=10):
    """Experimental image -> 256 x 256 network input.

    'fixed'       : r / 2000, crop `cut` px each side, resize
    'dataset_max' : crop, resize, subtract the mean of a corner x corner region, / real_max
    """
    if norm == 'fixed':
        return resize_image((r / FIXED_REAL_SCALE)[cut:-cut, cut:-cut])
    img = resize_image(np.asarray(r, dtype=float)[cut:-cut, cut:-cut])
    img = img - img[:corner, :corner].mean()
    return img / real_max if real_max is not None else img


def real_dataset_max(real_data, cut=50, corner=10):
    """Maximum background-subtracted intensity over an experimental dataset."""
    return max(prep_real(r, 'dataset_max', cut, None, corner).max() for r in real_data)


def _prepared(real_dir, norm, cut, select=None):
    real_data = load_real(real_dir)
    real_max = real_dataset_max(real_data, cut) if norm == 'dataset_max' else None
    if select is not None:
        real_data = [real_data[i] for i in select]
    return [prep_real(r, norm, cut, real_max) for r in real_data]


def _predict(model, norm_in):
    phase = model(torch.from_numpy(norm_in).float().unsqueeze(0).unsqueeze(0))
    I_out = propagator(phase.detach().squeeze(0).squeeze(0).numpy()).squeeze(0).squeeze(0) ** 2
    return match_mean_std(resize_image(I_out.numpy()), norm_in), phase


def get_all_real(model, real_dir, norm='fixed', select=None, cut=50, plot=False, cbar=False):
    """MSE and SSIM between experimental images and predictions (mean/std matched)."""
    metrics = {'MSE': [], 'SSIM': []}
    for norm_in in _prepared(real_dir, norm, cut, select):
        out_, _ = _predict(model, norm_in)
        if plot:
            plot_twoer(out_, norm_in, cbar=cbar)
        metrics['MSE'].append(mse(out_, norm_in))
        metrics['SSIM'].append(SSIM(out_, norm_in))
    return metrics


def get_just_real_im(real_dir, norm='fixed', select=None, cut=50, native=True):
    """Experimental images for the GS baseline.

    native=True (as used for the GS figures): full camera resolution, no crop or resize;
    'fixed' -> r / 2000, 'dataset_max' -> (r - corner mean) / max over the set.
    native=False: exactly the 256 x 256 network input (prep_real).
    """
    if not native:
        return _prepared(real_dir, norm, cut, select)
    real_data = load_real(real_dir)
    if norm == 'fixed':
        ims = [r / FIXED_REAL_SCALE for r in real_data]
    else:
        ims = [np.asarray(r, dtype=float) - np.asarray(r, dtype=float)[:10, :10].mean() for r in real_data]
        top = max(im.max() for im in ims)
        ims = [im / top for im in ims]
    return ims if select is None else [ims[i] for i in select]


def get_ims_real(model, real_dir, norm='fixed', select=None, cut=50):
    outs, ins = [], []
    for norm_in in _prepared(real_dir, norm, cut, select):
        outs.append(_predict(model, norm_in)[0])
        ins.append(norm_in)
    return outs, ins


def get_ims_real_phase(model, real_dir, norm='fixed', select=None, cut=50):
    return [model(torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0))
            for x in _prepared(real_dir, norm, cut, select)]
