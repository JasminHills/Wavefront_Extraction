"""Simple-model variant (table 1): encoder-decoder without skip connections, PIL."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_common as tc  # noqa: E402
import torchLASY_V4  # noqa: E402

from simpencdec import SimpleResEncoderDecoder  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
args = tc.parse_args(data_dir='data_15000/', size=5000, model_dir='models/simpler_mod_big', n_epochs=500)
make_pil = lambda scale: torchLASY_V4.PhysicsInformedLoss(9, device=DEVICE, norms='none', scale_val=np.sqrt(scale))
tc.train(SimpleResEncoderDecoder(1, 1), tc.build_dataset(args.data_dir, args.size), tc.pil_step(make_pil),
         args.model_dir, args.data_dir, args.epochs, 'PhysicsInformedLoss', norm=args.norm)
