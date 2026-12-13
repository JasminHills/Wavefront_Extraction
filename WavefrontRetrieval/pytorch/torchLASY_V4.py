"""Differentiable angular-spectrum propagation and the physics-informed loss (PIL).

One module for both geometries (9 mm and 18 mm focus-to-mirror distance) and for
noise-augmented training. A Gaussian focal spot (w0 = 30 um, 800 nm, 0.4 J) is
back-propagated by f0 with LASY to give the base field at the plasma mirror on a
2000 x 2000 grid over 1 x 1 mm. A phase map defined over +/- phse_ext um is padded onto
that grid, applied to the field and propagated forward by f0 with torch FFTs so gradients
flow through the propagation.
"""
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from lasy.laser import Laser
from lasy import profiles

import Noise_adder as na

WAVELENGTH = 800e-9
SPOT_SIZE = 30e-6        # w0 at focus
ENERGY = 0.4             # J
TAU = 42e-15             # s
WINDOW = 500e-6          # half-width of the propagation grid (1 x 1 mm)
N_GRID = 2000
DEFAULT_PHSE_EXT = {9: 200, 18: 350}   # half-width (um) of the phase-map region at the mirror


def showxy(laser, **kw):
    """Show a 2D image of a LASY laser amplitude."""
    temporal_field = laser.grid.get_temporal_field()
    E = temporal_field[:, :, temporal_field.shape[-1] // 2]
    extent = [laser.grid.lo[1], laser.grid.hi[1], laser.grid.lo[0], laser.grid.hi[0]]
    plt.imshow(abs(E), extent=extent, aspect="auto", origin="lower", **kw)
    cb = plt.colorbar()
    cb.set_label("$|E_{envelope}|$ (V/m) ", fontsize=12)
    plt.xlabel("y (m)", fontsize=12)
    plt.ylabel("x (m)", fontsize=12)
    plt.show()
    return abs(E)


def _pad_offsets(H, W, img_extent, target_extent):
    dx = (img_extent[1] - img_extent[0]) / W
    dy = (img_extent[3] - img_extent[2]) / H
    target_nx = int(round((target_extent[1] - target_extent[0]) / dx))
    target_ny = int(round((target_extent[3] - target_extent[2]) / dy))
    x_offset = int(round((img_extent[0] - target_extent[0]) / dx))
    y_offset = int(round((img_extent[2] - target_extent[2]) / dy))
    y1_t, y2_t = max(0, y_offset), min(target_ny, y_offset + H)
    x1_t, x2_t = max(0, x_offset), min(target_nx, x_offset + W)
    y1_i, x1_i = max(0, -y_offset), max(0, -x_offset)
    return (target_ny, target_nx,
            slice(y1_t, y2_t), slice(x1_t, x2_t),
            slice(y1_i, y1_i + (y2_t - y1_t)), slice(x1_i, x1_i + (x2_t - x1_t)))


def pad_image_stack_to_extent_torch(images, img_extent, target_extent, pad_value=0.0):
    """Zero-pad a stack [B,H,W] or [B,C,H,W] defined over img_extent onto target_extent."""
    if images.ndim not in (3, 4):
        raise ValueError("Input must be [B,H,W] or [B,C,H,W]")
    H, W = images.shape[-2:]
    ny, nx, ys_t, xs_t, ys_i, xs_i = _pad_offsets(H, W, img_extent, target_extent)
    padded = torch.full((*images.shape[:-2], ny, nx), pad_value, dtype=images.dtype, device=images.device)
    padded[..., ys_t, xs_t] = images[..., ys_i, xs_i]
    return padded


def pad_image_to_extent_torch(image, img_extent, target_extent, pad_value=0.0):
    """Zero-pad a single image [H,W] (or [H,W,C]) defined over img_extent onto target_extent."""
    H, W = image.shape[:2]
    ny, nx, ys_t, xs_t, ys_i, xs_i = _pad_offsets(H, W, img_extent, target_extent)
    padded = torch.full((ny, nx, *image.shape[2:]), pad_value, dtype=image.dtype, device=image.device)
    padded[ys_t, xs_t] = image[ys_i, xs_i]
    return padded


class TorchLaser:
    """Complex field on a fixed grid with torch-native angular-spectrum propagation."""

    def __init__(self, field, wavelength, extent, device="cpu"):
        self.field = field.to(torch.complex64).to(device)
        self.wavelength = wavelength
        self.extent = extent
        self.device = device
        self.H, self.W = field.shape
        self.dx = (extent[1] - extent[0]) / self.W
        self.dy = (extent[3] - extent[2]) / self.H

    @classmethod
    def from_lasy(cls, lasy_obj, device="cpu", wavelength=WAVELENGTH):
        field_np = lasy_obj.grid.get_temporal_field()
        E0 = field_np[:, :, field_np.shape[-1] // 2]
        field_torch = torch.tensor(np.real(E0), dtype=torch.float32) + 1j * torch.tensor(np.imag(E0), dtype=torch.float32)
        extent = (lasy_obj.grid.lo[0], lasy_obj.grid.hi[0], lasy_obj.grid.lo[1], lasy_obj.grid.hi[1])
        return cls(field_torch, wavelength=wavelength, extent=extent, device=device)

    def add_phase(self, base_field, phase_map):
        """Multiply the field by exp(i * phase) (phase in radians)."""
        return base_field * torch.exp(1j * phase_map.to(self.device))

    def propagate(self, field, distance_m):
        """Angular-spectrum propagation of [H,W], [B,H,W] or [B,1,H,W] by distance_m."""
        field = field.to(self.device).to(torch.complex64)
        if field.ndim == 2:
            field = field.unsqueeze(0)
        if field.ndim == 4:
            if field.shape[1] != 1:
                raise ValueError("propagate: unsupported channel dim >1")
            field = field.squeeze(1)
        elif field.ndim != 3:
            raise ValueError("propagate: unsupported field ndim")
        _, H, W = field.shape

        x_min, x_max, y_min, y_max = self.extent
        fx = torch.fft.fftfreq(W, (x_max - x_min) / W).to(self.device)
        fy = torch.fft.fftfreq(H, (y_max - y_min) / H).to(self.device)
        FX, FY = torch.meshgrid(fx, fy, indexing="xy")
        arg = torch.clamp((1.0 / self.wavelength**2) - (FX**2 + FY**2), min=0.0)   # drop evanescent waves
        H_prop = torch.exp(1j * 2 * torch.pi * distance_m * torch.sqrt(arg))

        field_prop = torch.fft.ifft2(torch.fft.fft2(field) * H_prop)
        if field_prop.shape[0] == 1:
            return field_prop.squeeze(0)
        return field_prop

    def propagate_in_chunks_new(self, field_batch, distance_m, chunk_size=1):
        """Propagate [B,...] in chunks to bound GPU memory; [H,W] in gives [H,W] out."""
        single_input = field_batch.dim() == 2
        if single_input:
            field_batch = field_batch.unsqueeze(0)
        results = []
        for i in range(0, field_batch.shape[0], chunk_size):
            out_chunk = self.propagate(field_batch[i:i + chunk_size], distance_m)
            if out_chunk.dim() == 2:
                out_chunk = out_chunk.unsqueeze(0)
            results.append(out_chunk)
            torch.cuda.empty_cache()
        result = torch.cat(results, dim=0)
        return result[0] if single_input else result


class PhysicsInformedLoss(nn.Module):
    """Propagates a predicted phase to focus and compares the resulting intensity with the input.

    f0        : mirror-to-focus distance in mm (9 or 18).
    phse_ext  : half-width (um) of the phase-map region; defaults to 200 (9 mm) / 350 (18 mm).
    scale_val : amplitude normalisation; intensities are divided by scale_val**2.
    norms     : 'none' -> MSE on intensity (L_I), 'sqrt' -> MSE on amplitude (L_sqrt(I)).
    """

    def __init__(self, f0, device='cpu', phse_ext=None, scale_val=1e12, norms='none', **_unused):
        super().__init__()
        self.f0 = f0
        self.device = device
        self.norms = norms
        self.scale_val = scale_val
        self.mse = nn.MSELoss()
        if phse_ext is None:
            phse_ext = DEFAULT_PHSE_EXT[int(f0)]
        self.laser = TorchLaser.from_lasy(lasy_obj=self.laserGen(phse_ext), device=device)

    def laserGen(self, phse_ext):
        self.ls_extent = [-WINDOW, WINDOW, -WINDOW, WINDOW]
        self.phse_extent = [-phse_ext * 1e-6, phse_ext * 1e-6, -phse_ext * 1e-6, phse_ext * 1e-6]
        ls_profile = profiles.GaussianProfile(w0=SPOT_SIZE, wavelength=WAVELENGTH, tau=TAU, t_peak=0.0,
                                              laser_energy=ENERGY, pol=(1, 0))
        self.ls = Laser('xyt', (-WINDOW, -WINDOW, -2 * TAU), (WINDOW, WINDOW, 2 * TAU),
                        (N_GRID, N_GRID, 2), ls_profile)
        self.ls.propagate(-self.f0 * 1e-3)
        return self.ls

    def pad_and_resize(self, image, target_size):
        if image.ndim == 2:
            image = image.unsqueeze(0).unsqueeze(0)
        elif image.ndim == 3:
            image = image.unsqueeze(1)
        return F.interpolate(image, size=target_size, mode='bilinear', align_corners=False)

    def _field_at_focus(self, phase_on_grid, chunk_size=None):
        new_field = self.laser.add_phase(self.laser.field.detach(), phase_on_grid)
        if chunk_size is None:
            return self.laser.propagate(new_field, self.f0 * 1e-3)
        return self.laser.propagate_in_chunks_new(new_field, self.f0 * 1e-3, chunk_size=chunk_size)

    def add_phase_ext(self, phase):
        """Single phase map -> focal intensity |E|^2 on the 2000 x 2000 grid (used to generate data)."""
        padded = pad_image_to_extent_torch(phase, self.phse_extent, self.ls_extent)
        phase_resized = self.pad_and_resize(padded, (self.laser.H, self.laser.W))
        return torch.abs(self._field_at_focus(phase_resized)) ** 2

    def forward_no_loss(self, phase):
        """Single phase map -> focal amplitude |E| on the 2000 x 2000 grid (used in evaluation)."""
        padded = pad_image_to_extent_torch(phase, self.phse_extent, self.ls_extent)
        phase_resized = self.pad_and_resize(padded, (self.laser.H, self.laser.W))
        return torch.abs(self._field_at_focus(phase_resized, chunk_size=1))

    def forward(self, phase_pred, I_measured, noise_dicts=None, **_unused):
        """phase_pred: [B,H,W] radians; I_measured: [B,1,256,256] intensity (unnormalised).

        If noise_dicts is given, noise with the same parameters as the input is added to the
        predicted intensity before the loss (noise-augmented training).
        """
        padded = pad_image_stack_to_extent_torch(phase_pred, self.phse_extent, self.ls_extent)
        phase_resized = self.pad_and_resize(padded, (self.laser.H, self.laser.W))
        amp_pred = torch.abs(self._field_at_focus(phase_resized, chunk_size=8))
        # amplitude is bilinearly resampled to the 256 x 256 camera grid, then squared
        amp_pred = F.interpolate(amp_pred.unsqueeze(1), size=I_measured.shape[-2:], mode="bilinear", align_corners=False)

        if self.norms == 'none':
            I_pred = amp_pred ** 2
            if noise_dicts is not None:
                I_pred = na.add_noise_batch(I_pred, noise_dicts)
            return self.mse(I_pred / self.scale_val**2, I_measured / self.scale_val**2)
        if self.norms == 'sqrt':
            return self.mse(amp_pred / self.scale_val, torch.sqrt(I_measured + 1e-6) / self.scale_val)
        raise ValueError(f"unknown norms '{self.norms}'")
