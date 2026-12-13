"""Run from generation/ and make every scripts/<area>/ folder importable.

Imported at the top of each runnable script and by the first cell of each notebook,
so modules can keep importing each other by bare name (import dataset, import utils_0926, ...)
and cwd-relative paths (models/, data/, ../pytorch/) keep working.
"""
import os
import sys

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
GENERATION = os.path.dirname(SCRIPTS)
AREAS = ('common', 'data_generation', 'training', 'evaluation', 'baselines')

os.chdir(GENERATION)
for area in reversed(AREAS):
    path = os.path.join(SCRIPTS, area)
    if path not in sys.path:
        sys.path.insert(0, path)
