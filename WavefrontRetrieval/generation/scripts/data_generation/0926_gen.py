"""9 mm training data: 10,000 samples, 500 Zernike modes, seed 9 -> Tst_big_ag256/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import setup_paths  # noqa: E402,F401  (cd to generation/, make scripts/* importable)
import GenNew_torchNw as gt  # noqa: E402

opts = gt.parse_options()   # --amplitude uniform_int|log_uniform  --piston include|exclude
gt.runner('eg', 'Tst_big_ag', 10000, 500, 9, 9, amplitude=opts.amplitude, piston=opts.piston)
