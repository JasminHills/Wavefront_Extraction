"""Initialisation ensemble (uncertainty estimate). Usage: python train_PIL_seeds.py <seed>

Every seed uses the same 4,500/500 split (split seed 4) of the first 5,000 images.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import torch  # noqa: E402
import train_common as tc  # noqa: E402
import torchLASY_V4  # noqa: E402

import random  # noqa: E402
import numpy as np  # noqa: E402
from U1D import U1  # noqa: E402

seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
args = tc.parse_args(data_dir='data_15000/', size=5000, model_dir=f'models/dif_seeds/mod_{seed}', n_epochs=350)
model = U1(1, 1)
make_pil = lambda scale: torchLASY_V4.PhysicsInformedLoss(9, device=DEVICE, norms='none', scale_val=np.sqrt(scale))
tc.train(model, tc.build_dataset(args.data_dir, args.size), tc.pil_step(make_pil),
         args.model_dir, args.data_dir, args.epochs, 'PhysicsInformedLoss', random_seed=4, norm=args.norm)
