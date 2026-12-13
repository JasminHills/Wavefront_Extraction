"""Small PyTorch-only smoke check; no LASY or aotools required."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import setup_paths  # noqa: E402  (cd to generation/, make scripts/* importable)
import sys
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from wavefront_baselines import (
    BaselineProblem, initial_phases, direct_optimisation,
    alternating_projections,
)


def pad_image_to_extent_torch(image, img_extent, target_extent, pad_value=0):
    return F.pad(image, (4, 4, 4, 4), value=pad_value)


class TinyPIL:
    def __init__(self):
        self.f0 = 9
        self.scale_val = 1.0
        self.norms = 'none'
        self.phse_extent = (-1, 1, -1, 1)
        self.ls_extent = (-2, 2, -2, 2)
        self.laser = SimpleNamespace(field=torch.ones(16, 16, dtype=torch.complex64),
                                     H=16, W=16)
        self.laser.add_phase = lambda field, phase: field * torch.exp(1j * phase)
        generator = torch.Generator().manual_seed(2)
        self.transfer = torch.exp(1j * torch.randn(16, 16, generator=generator))
        self.laser.propagate = self.propagate

    def propagate(self, field, distance):
        transfer = self.transfer if distance > 0 else self.transfer.conj()
        return torch.fft.ifft2(torch.fft.fft2(field) * transfer)

    def pad_and_resize(self, image, size):
        return F.interpolate(image[None, None], size=size, mode='bilinear',
                             align_corners=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    pil = TinyPIL()
    phase = initial_phases((8, 8), 2, seed=9, rms_rad=0.3)[1]
    blank = BaselineProblem(pil, torch.ones(16, 16))
    target = blank.propagate(blank.field_from_phase(phase)).abs().square()
    problem = BaselineProblem(pil, target)
    starts = initial_phases((8, 8), 2, seed=11, rms_rad=0.2)
    direct, _ = direct_optimisation(problem, starts, iterations=150)
    gs, _ = alternating_projections(problem, starts, iterations=150)
    assert direct.objective < direct.history[0]['objective']
    assert gs.objective < gs.history[0]['objective']
    assert direct.phase_rad.shape == (8, 8)
    assert gs.phase_rad.shape == (16, 16)
    assert torch.isfinite(direct.phase_rad).all()
    assert torch.isfinite(gs.phase_rad).all()
    print('Smoke checks passed:', direct.objective, gs.objective)
