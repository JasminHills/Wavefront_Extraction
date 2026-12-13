"""18 mm training data: 15,000 samples, up to 500 Zernike modes, seed 8 -> nw_18_big256/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import GenNew_torchNw as gt  # noqa: E402

opts = gt.parse_options()   # --amplitude uniform_int|log_uniform  --piston include|exclude
gt.runner('eg', 'nw_18_big', 15000, 500, 18, 8, amplitude=opts.amplitude, piston=opts.piston)
