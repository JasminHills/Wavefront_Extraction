import matplotlib.image as img
import matplotlib.pyplot as plt
import numpy as np
import scipy
import torch

def noise_range():
    noise_range=[[0.004, 0.01], [20, 55],[0, 0.015], [0, 0.06], [2, 6], [400, 400],[0.005, 0.03],[-50, 50], [-50, 50]]
    noise_labels=['background', 'poisson_scale', 'read_noise', 'pixel_variation', 'spc', 'decay', 'amplitude', 'offset', 'offset2']
    noise_ranges={}
    for i, label in enumerate(noise_labels):
            noise_ranges[label]=noise_range[i]
    return noise_ranges

def add_noise_batch(norm_batch, noise_dicts):
    """
    norm_batch:   Tensor [B, C, H, W]
    noise_dicts:  list of B noise dictionaries
    """

    B = norm_batch.shape[0]

    if len(noise_dicts) != B:
        raise ValueError(
            f"Got batch size {B}, but {len(noise_dicts)} noise dictionaries"
        )

    noisy_batch = []

    for i in range(B):

        img = norm_batch[i:i+1]

        noise_values = noise_dicts[i]

        noisy_img = add_noise_torch(img, noise_values)

        noisy_batch.append(noisy_img)

    return torch.cat(noisy_batch, dim=0)

def evaluate_focal_spot_statistics(
    image,
    background_mask=None,
    signal_mask=None,
    saturation=None
):
    """
    Evaluate statistics of an experimental focal-spot image.

    Parameters
    ----------
    image : 2D numpy.ndarray
        Experimental focal-spot image.

    background_mask : 2D boolean numpy.ndarray, optional
        Mask selecting pixels containing only background.

    signal_mask : 2D boolean numpy.ndarray, optional
        Mask selecting the focal-spot signal.

    saturation : float, optional
        Detector saturation value.

    Returns
    -------
    stats : dict
        Dictionary containing image statistics.
    """

    image = np.asarray(image, dtype=float)

    valid = np.isfinite(image)

    stats = {}

    values = image[valid]

    stats["global_mean"] = np.mean(values)
    stats["global_std"] = np.std(values)
    stats["global_variance"] = np.var(values)
    stats["global_min"] = np.min(values)
    stats["global_max"] = np.max(values)

    if background_mask is not None:

        bg = image[background_mask & valid]

        stats["background_mean"] = np.mean(bg)
        stats["background_std"] = np.std(bg)
        stats["background_variance"] = np.var(bg)

    if signal_mask is not None:

        signal = image[signal_mask & valid]

        stats["signal_mean"] = np.mean(signal)
        stats["signal_std"] = np.std(signal)
        stats["signal_variance"] = np.var(signal)

        if background_mask is not None:

            bg_mean = stats["background_mean"]

            signal_corrected = signal - bg_mean

            stats["signal_mean_corrected"] = np.mean(
                signal_corrected
            )

            stats["signal_std_corrected"] = np.std(
                signal_corrected
            )

            stats["SNR"] = (
                np.mean(signal_corrected)
                / stats["background_std"]
            )

    if saturation is not None:

        saturated = image >= saturation

        stats["saturated_pixels"] = np.sum(saturated)
        stats["saturation_fraction"] = (
            np.sum(saturated) / image.size
        )

    return stats


def add_focal_spot_noise(
    image,
    poisson_scale=1e1,
    read_noise=3.0,
    background=0.0,
    pixel_variation=0.0,
    rng=None
):
    """
    Add realistic camera noise to a focal-spot image.

    Parameters
    ----------
    image : numpy.ndarray
        Ideal focal-spot intensity distribution.

    photons : float
        Number of photons corresponding to the maximum
        input intensity.

    read_noise : float
        RMS Gaussian read noise in electrons.

    background : float
        Background photon/electron level.

    dark_noise : float
        RMS Gaussian dark-current noise.

    gain : float
        Camera conversion gain.

    pixel_variation : float
        Fractional pixel sensitivity variation.
        0.01 = 1%.

    """

    if rng is None:
        rng = np.random.default_rng()

    image = np.asarray(image, dtype=float)

    image_min = np.min(image)
    image_max = np.max(image)

    if image_max <= image_min:
        raise ValueError("Input image must contain non-zero intensity variation.")

    normalised = image/image_max # (image - image_min) / (image_max - image_min)

    normalised += background

    photon_counts = rng.poisson(normalised)/poisson_scale+normalised

    if pixel_variation > 0:

        sensitivity = rng.normal(
            loc=1.0,
            scale=pixel_variation,
            size=image.shape
        )

        sensitivity = np.maximum(sensitivity, 0)

        photon_counts *= sensitivity

    signal = photon_counts.astype(float)

    if read_noise > 0:
        signal += rng.normal(
            loc=0.0,
            scale=read_noise,
            size=image.shape
        )

    signal = signal+abs(np.min(signal))

    return signal*image_max #.astype(np.uint16)

import torch

def add_focal_spot_noise_t(
    image,
    poisson_scale=1e1,
    read_noise=3.0,
    background=0.0,
    pixel_variation=0.0,
    rng=None
):
    """
    Add realistic camera noise to a focal-spot image.

    Parameters
    ----------
    image : torch.Tensor
        Ideal focal-spot intensity distribution.

    poisson_scale : float
        Scaling factor for photon shot noise.

    read_noise : float
        RMS Gaussian read noise.

    background : float
        Background photon/electron level.

    pixel_variation : float
        Fractional pixel sensitivity variation.
        0.01 = 1%.
    """

    image = image.to(dtype=torch.float32)

    image_min = torch.min(image)
    image_max = torch.max(image)

    if image_max <= image_min:
        raise ValueError("Input image must contain non-zero intensity variation.")

    normalised = image / image_max

    normalised = normalised.add(background[0])

    poisson_noise = torch.poisson(normalised)
    photon_counts = poisson_noise / poisson_scale[0] + normalised

    if pixel_variation > 0:

        sensitivity = torch.normal(
            mean=1.0,
            std=pixel_variation[0],
            size=image.shape,
            device=image.device,
            dtype=image.dtype
        )

        sensitivity = torch.clamp(sensitivity, min=0)

        photon_counts = photon_counts * sensitivity

    signal = photon_counts

    if read_noise > 0:
        signal = signal + torch.normal(
            mean=0.0,
            std=read_noise[0],
            size=image.shape,
            device=image.device,
            dtype=image.dtype
        )

    signal = signal + torch.abs(torch.min(signal))

    return signal * image_max

def add_spher(img_, amplitude, spc, decay, offset=[0, 0]):

    if img_.ndim == 3:
        img_ = img_.mean(axis=2)

    ny, nx = img_.shape

    y, x = np.indices((ny, nx))

    cx = nx / 2+offset[0]
    cy = ny / 2+offset[1]

    r = np.sqrt((x - cx)**2 + (y - cy)**2)

    ring_spacing = spc

    ring_amplitude = amplitude

    decay_radius = decay

    phase = 0.0

    rings = np.cos(
        2 * np.pi * r / ring_spacing + phase
    )

    envelope = np.exp(
        -(r / decay_radius)**2
    )

    ring_pattern = ring_amplitude * envelope * rings

    simulated = img_ * (1 + ring_pattern)

    simulated = np.clip(simulated, 0, np.max(img_))
    return simulated

import torch

def add_spher_t(img_, amplitude, spc, decay, offset=[0, 0]):

    nb, ni, ny, nx = img_.shape

    device = img_.device
    dtype = img_.dtype

    y, x = torch.meshgrid(
        torch.arange(ny, device=device, dtype=dtype),
        torch.arange(nx, device=device, dtype=dtype),
        indexing="ij"
    )

    cx = nx / 2 + offset[0]
    cy = ny / 2 + offset[1]

    r = torch.sqrt(
        (x - cx) ** 2 +
        (y - cy) ** 2
    )

    ring_spacing = spc[0]
    ring_amplitude = amplitude[0]
    decay_radius = decay[0]

    phase = 0.0

    rings = torch.cos(
        2 * torch.pi * r / ring_spacing + phase
    )

    envelope = torch.exp(
        -(r / decay_radius) ** 2
    )
    ring_pattern = ring_amplitude * envelope * rings

    simulated = img_ * (1 + ring_pattern)

    simulated = torch.clamp(
        simulated,
        min=0,
        max=torch.max(img_).detach()
    )

    return simulated


def add_noise(norm_img, noise_values):
    noisy_im=add_focal_spot_noise(
        norm_img,
        poisson_scale=noise_values['poisson_scale'],
        read_noise=noise_values['read_noise'],
        background=noise_values['background'],
        pixel_variation=noise_values['pixel_variation'], # pixel to pixel noise
    )
    noisy_im=add_spher(noisy_im, noise_values['amplitude'],  noise_values['spc'], noise_values['decay'], noise_values['offset'])

    if not np.all(np.array(noise_values['offset2'], dtype=object) == [None, None]):
        noisy_im=add_spher(noisy_im, noise_values['amplitude'],  noise_values['spc'], noise_values['decay'], noise_values['offset2'])

    return noisy_im

def add_noise_torch(norm_img, noise_values):
    noisy_im=add_focal_spot_noise_t(
        norm_img,
        poisson_scale=noise_values['poisson_scale'],
        read_noise=noise_values['read_noise'],
        background=noise_values['background'],
        pixel_variation=noise_values['pixel_variation'], # pixel to pixel noise
    )
    noisy_im=add_spher_t(noisy_im, noise_values['amplitude'],  noise_values['spc'], noise_values['decay'], noise_values['offset'])

    if not np.all(np.array(noise_values['offset2'], dtype=object) == [None, None]):
        noisy_im=add_spher_t(noisy_im, noise_values['amplitude'],  noise_values['spc'], noise_values['decay'], noise_values['offset2'])

    return noisy_im

def generate_values(noise_ranges):
    rng = np.random.default_rng()
    noise_values={}
    for key, value in noise_ranges.items():
        if 'offset' in key:
            sz=2
        else:
            sz=1
        val_out=rng.uniform(low=value[0], high=value[1], size= sz)
        noise_values[key]=val_out
    return noise_values


def plot_with_out_noise(norm_img,noisy_img, image_eg):
    # NOTE: broken as in the original -- `norm` and `um_per_pix` are not defined in this module.
    in_arr=img.imread(image_eg)

    arr=in_arr/np.max(in_arr)

    vmin = min(norm_img.min(), noisy_img.min(), arr.min() )
    vmax = max(norm_img.max(), noisy_img.max(), arr.max())

    fig = plt.figure(figsize=(10, 4))

    gs = fig.add_gridspec(
        1, 4,
         width_ratios=[1, 1, 1, 0.1], height_ratios=[1],
        wspace=0.3
    )

    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[0, 2])
    ]

    cax = fig.add_subplot(gs[0, 3])

    im1 = axes[0].imshow(norm_img, vmin=vmin, vmax=vmax)

    im2 = axes[1].imshow(noisy_img, vmin=vmin, vmax=vmax)
    arr_red=scipy.ndimage.zoom(norm, 256/np.shape(norm)[0], order=0)
    im3 = axes[2].imshow(arr, vmin=vmin, vmax=vmax)

    for ax in axes[:2]:
        ax.axes.xaxis.set_visible(False)
        ax.axes.yaxis.set_visible(False)
    um_per_pix
    axes[2].axes.xaxis.set_visible(False)
    axes[2].axes.yaxis.set_visible(False)
    cx, cy=np.unravel_index(np.argmax(arr), arr.shape)#np.argmax(arr)
    axes[2].set_xlim(cy-300/um_per_pix, cy+300/um_per_pix)
    axes[2].set_ylim(cx-300/um_per_pix, cx+300/um_per_pix)
    cb=fig.colorbar(im3, cax=cax)
    cb.set_label(label='Normalised Intensity (Arb.)', size=14)
    cb.ax.tick_params(labelsize=14)
    plt.savefig('Example_Noise_1.svg', bbox_inches='tight')
    plt.show()
