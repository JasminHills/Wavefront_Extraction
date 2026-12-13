"""Additional-noise variant (table 1): PIL with noise added to input and prediction on alternate epochs."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_common as tc  # noqa: E402
import torchLASY_V4  # noqa: E402

from U1D import U1  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
args = tc.parse_args(data_dir='Tst_big_ag256/', size=5000, model_dir='models/Long_mods/mod_noise', n_epochs=500)
make_pil = lambda scale: torchLASY_V4.PhysicsInformedLoss(9, device=DEVICE, norms='none', scale_val=np.sqrt(scale))
tc.train(U1(1, 1), tc.build_dataset(args.data_dir, args.size), tc.pil_step(make_pil),
         args.model_dir, args.data_dir, args.epochs, 'PhysicsInformedLoss', noise=True, norm=args.norm)
