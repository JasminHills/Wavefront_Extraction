"""Simulated training data: random Zernike wavefronts at the plasma mirror -> focal-spot intensity.

For each sample a Zernike coefficient vector (Noll normalised, aotools ordering where index 0 is
piston) is drawn with magnitude ~ 1/radial order and normalised so sum|c| = wavelength in nm (800),
then multiplied by WFE * 1e-3, i.e. sum|c| = 0.8 * WFE rad. The phase map (PUPIL_PX pixels across
the phase region) is applied to the base field of torchLASY_V4.PhysicsInformedLoss and propagated
to focus. Phase and intensity are resampled (nearest neighbour) to 256 x 256 and written to
<out_dir>256/psf_<i>.fits with HDUs [coefficients, PHASE, INFOCUS, OUTFOCUS] (INFOCUS == OUTFOCUS).

Options (defaults reproduce the datasets used for the paper's models):
  amplitude = 'uniform_int' : WFE ~ randint(*wfe_range) per sample (original)
              'log_uniform' : WFE log-uniform over log_range, Latin-hypercube stratified
  piston    = 'include'     : coefficient i -> aotools/Noll index i+1, so index 0 is piston (original)
              'exclude'     : coefficient i -> Noll index i+2, piston removed, and the 1/n weighting
                              uses the correct radial order of every mode

Per geometry:
  9 mm : all n_zernike modes populated, WFE ~ randint(5, 100), 200 px over 400 um
  18 mm: a random number of modes, randint(30, 500), populated per sample,
         WFE ~ randint(10, 80), 350 px over 700 um
"""
import os
import sys

import aotools
import numpy as np
import scipy.ndimage
from scipy.stats import qmc
import torch
from astropy.io import fits

sys.path.insert(0, '../pytorch/')
from torchLASY_V4 import PhysicsInformedLoss  # noqa: E402

WAVELENGTH = 800e-9
GEOMETRY = {
    9:  dict(pupil_px=200, phse_ext=200, wfe_range=(5, 100), random_terms=False),
    18: dict(pupil_px=350, phse_ext=350, wfe_range=(10, 80), random_terms=True),
}
# log-uniform amplitude range; A = 0.5 gives ~0.003 um and A = 99 ~0.8 um RMS WFE at 9 mm
LOG_RANGE = (0.5, 99)


def radial_orders(n_zernike):
    """Radial order of each coefficient for Noll indices 2, 3, 4, ... (1, 1, 2, 2, 2, 3, ...)."""
    orders = []
    for i in range(1, n_zernike):
        for _ in range(i + 1):
            if len(orders) < n_zernike:
                orders.append(i)
    return orders


def ZernikeGen(n_psfs, n_zernike, seed, random_terms=False):
    """Random coefficient vectors, each normalised to sum|c| = wavelength in nm."""
    np.random.seed(seed=seed)
    orders = radial_orders(n_zernike)
    coeffs = np.zeros((n_psfs, n_zernike))
    for j in range(n_psfs):
        c = np.random.random(n_zernike) - 0.5
        terms = int(np.random.randint(30, 500)) if random_terms else n_zernike
        for i in range(terms):
            coeffs[j, i] = c[i] / orders[i]
    return np.array([row / np.abs(row).sum() * WAVELENGTH * 1e9 for row in coeffs])


def amplitudes(n, f0, amplitude='uniform_int', seed=0, log_range=LOG_RANGE):
    """Amplitude scale per sample. 'uniform_int' draws lazily from the global RNG (None here)."""
    if amplitude == 'uniform_int':
        return [None] * n
    if amplitude == 'log_uniform':
        u = qmc.LatinHypercube(d=1, seed=seed).random(n)[:, 0]
        lo, hi = np.log10(log_range[0]), np.log10(log_range[1])
        return list(10 ** (lo + u * (hi - lo)))
    raise ValueError(f"unknown amplitude option '{amplitude}'")


def phase_from_coeffs(c, WFE, pupil_px, piston='include'):
    cc = c * WFE * 1e-3
    if piston == 'exclude':
        cc = np.concatenate([[0.0], cc])          # first aotools mode (piston) set to zero
    elif piston != 'include':
        raise ValueError(f"unknown piston option '{piston}'")
    return aotools.functions.zernike.phaseFromZernikes(cc, int(pupil_px), norm='noll')


def to_256(arr):
    return scipy.ndimage.zoom(arr, 256 / np.shape(arr)[0], order=0)


def LaserProp(i, c, f0, out_dir, pil, WFE=None, piston='include'):
    g = GEOMETRY[int(f0)]
    if WFE is None:
        WFE = np.random.randint(*g['wfe_range'])
    phs = phase_from_coeffs(c, WFE, g['pupil_px'], piston)
    intensity = to_256(pil.add_phase_ext(torch.from_numpy(phs)).cpu().detach().numpy())
    hdus = fits.HDUList([
        fits.PrimaryHDU((c * WFE * 1e-3).astype(np.float32)),
        fits.ImageHDU(to_256(phs).astype(np.float32), name='PHASE'),
        fits.ImageHDU(intensity.astype(np.float32), name='INFOCUS'),
        fits.ImageHDU(intensity.astype(np.float32), name='OUTFOCUS'),
    ])
    hdus[0].header['WFE'] = float(WFE)            # amplitude scale used for this sample
    hdus[0].header['PISTON'] = piston
    hdus.writeto(os.path.join(out_dir, f"psf_{i}.fits"), overwrite=True)


def runner(nm, filnm, n_psfs, n_zernike, f0, seed, amplitude='uniform_int', piston='include'):
    """Generate n_psfs samples into <filnm>256/. `nm` is unused (kept for the existing call sites)."""
    f0, n_psfs, seed = int(f0), int(n_psfs), int(seed)
    g = GEOMETRY[f0]
    out_dir = filnm + '256'
    os.makedirs(out_dir, exist_ok=True)
    coeffs = ZernikeGen(n_psfs, int(n_zernike), seed, random_terms=g['random_terms'])
    amps = amplitudes(n_psfs, f0, amplitude, seed)
    pil = PhysicsInformedLoss(f0, phse_ext=g['phse_ext'], device='cpu')
    for i, (c, WFE) in enumerate(zip(coeffs, amps)):
        LaserProp(i, c, f0, out_dir, pil, WFE, piston)


def parse_options(argv=None):
    """--amplitude {uniform_int,log_uniform} --piston {include,exclude} (used by the launchers)."""
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--amplitude', choices=['uniform_int', 'log_uniform'], default='uniform_int')
    p.add_argument('--piston', choices=['include', 'exclude'], default='include')
    return p.parse_known_args(argv)[0]


# --- single 9 mm samples for the out-of-distribution study -------------------------------------

def ood_get_phse(f0, WFE, n_zernike, seed=10, piston='include'):
    c = ZernikeGen(1, int(n_zernike), int(seed))[0]
    return to_256(phase_from_coeffs(c, WFE, GEOMETRY[9]['pupil_px'], piston))


def ood_laser_2(f0, WFE, n_zernike, seed=10, piston='include'):
    c = ZernikeGen(1, int(n_zernike), int(seed))[0]
    phs = phase_from_coeffs(c, WFE, GEOMETRY[9]['pupil_px'], piston)
    pil = PhysicsInformedLoss(int(f0), phse_ext=GEOMETRY[9]['phse_ext'], device='cpu')
    intensity = pil.add_phase_ext(torch.from_numpy(phs)).cpu().detach().numpy()
    return to_256(intensity), to_256(phs)


if __name__ == "__main__":
    _, filnm, n_psfs, n_zernike, f0, seed = sys.argv[:6]
    opts = parse_options(sys.argv[6:])
    runner('eg', filnm, n_psfs, n_zernike, f0, seed, opts.amplitude, opts.piston)
