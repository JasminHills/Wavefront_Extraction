import numpy as np
import matplotlib.pyplot as plt
import scipy

def pad_with(vector, pad_width, iaxis, kwargs):
    pad_value = kwargs.get('padder', 10)
    vector[:pad_width[0]] = pad_value
    vector[-pad_width[1]:] = pad_value

def showxy(laser, **kw):
    """
    Show a 2D image of the laser amplitude.

    Parameters
    ----------
    **kw: additional arguments to be passed to matplotlib's imshow command
    """
    temporal_field = laser.grid.get_temporal_field()
    i_slice = int(temporal_field.shape[-1] // 2)
    E = temporal_field[:,:,  i_slice]
    extent = [
            laser.grid.lo[1],
            laser.grid.hi[1],
            laser.grid.lo[0],
            laser.grid.hi[0],
        ]

    plt.imshow(np.abs(E)**2, extent=extent, aspect="auto", origin="lower", **kw)
    cb = plt.colorbar()
    cb.set_label("$|E_{envelope}|$ (V/m) ", fontsize=12)
    plt.xlabel("y ($\\mu m$)", fontsize=12)
    plt.ylabel("x ($\\mu m$)", fontsize=12)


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
