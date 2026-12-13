"""Direct phase-loss baseline (table 1): U-Net trained with MSE on the phase map."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import torch  # noqa: E402
import train_common as tc  # noqa: E402
import torchLASY_V4  # noqa: E402

import torch.nn as nn  # noqa: E402
from U1D import U1  # noqa: E402

args = tc.parse_args(data_dir='Tst_big_ag256/', size=5000, model_dir='models/Long_mods/mod_phase', n_epochs=500)
tc.train(U1(1, 1), tc.build_dataset(args.data_dir, args.size), tc.phase_step(nn.MSELoss()),
         args.model_dir, args.data_dir, args.epochs, 'MSELoss', norm=args.norm)
