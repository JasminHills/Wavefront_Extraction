"""Baselines for the supplied torchLASY_V4.PhysicsInformedLoss.

Phase arguments and returned aberrations are radians. No LASY import is needed
here: pass an already constructed PhysicsInformedLoss instance.
"""
from dataclasses import dataclass
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

@dataclass
class Reconstruction:
    phase_rad: torch.Tensor
    intensity: torch.Tensor
    objective: float
    intensity_mse_scaled: float
    history: list
    elapsed_seconds: float
    restart: int
    phase_grid: str


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _image(value, device):
    x = torch.as_tensor(value, dtype=torch.float32, device=device).squeeze()
    if x.ndim != 2 or not torch.isfinite(x).all() or x.min() < 0 or x.max() <= 0:
        raise ValueError('Expected one finite, nonnegative, nonzero 2D intensity image.')
    return x.detach()


class BaselineProblem:
    def __init__(self, pil, measured_intensity):
        self.pil = pil
        self.device = pil.laser.field.device
        self.target = _image(measured_intensity, self.device)
        self.base = pil.laser.field.detach()
        self.distance = pil.f0 * 1e-3
        self.scale = float(pil.scale_val)
        if self.scale <= 0 or pil.norms not in ('none', 'sqrt', 'log'):
            raise ValueError('Invalid scale_val or unsupported norms setting.')

    def embed_phase(self, phase):
        # Use the supplied module's exact padding + resizing helper.
        # Access via the class module so there is no hard-coded import path.
        import sys
        module = sys.modules[type(self.pil).__module__]
        padded = module.pad_image_to_extent_torch(
            phase, self.pil.phse_extent, self.pil.ls_extent, pad_value=0.0
        )
        return self.pil.pad_and_resize(
            padded, (self.pil.laser.H, self.pil.laser.W)
        )[0, 0]

    def field_from_phase(self, phase):
        return self.pil.laser.add_phase(self.base, self.embed_phase(phase))

    def propagate(self, field, reverse=False):
        return self.pil.laser.propagate(
            field, -self.distance if reverse else self.distance
        ).squeeze()

    def observe_amplitude(self, camera_field):
        # Matches PhysicsInformedLoss.forward: resize |E|, NOT |E|^2.
        return F.interpolate(
            camera_field.abs()[None, None], size=self.target.shape,
            mode='bilinear', align_corners=False
        )[0, 0]

    def loss_from_amplitude(self, amplitude):
        # Preserve the supplied forward() equations, including its log epsilon
        # placement. This does NOT introduce per-image max normalisation.
        eps = 1e-6
        if self.pil.norms == 'none':
            return F.mse_loss((amplitude / self.scale)**2,
                              self.target / self.scale**2)
        if self.pil.norms == 'sqrt':
            return F.mse_loss(amplitude / self.scale,
                              torch.sqrt(self.target + eps) / self.scale)
        return F.mse_loss(
            torch.log((amplitude / self.scale)**2 + eps),
            torch.log(self.target / self.scale**2) + eps
        )

    def evaluate_field(self, field):
        camera = self.propagate(field)
        amplitude = self.observe_amplitude(camera)
        objective = self.loss_from_amplitude(amplitude)
        mse = F.mse_loss((amplitude / self.scale)**2,
                         self.target / self.scale**2)
        return objective, mse, amplitude.square(), camera


def initial_phases(phase_shape=(200, 200), n_starts=8,
                   seed=123, rms_rad=1.0, device='cpu'):
    """Zero start plus smooth random starts, shared across both baselines."""
    if n_starts < 1:
        raise ValueError('n_starts must be >= 1.')
    generator = torch.Generator(device=device).manual_seed(seed)
    starts = [torch.zeros(phase_shape, device=device)]
    for _ in range(n_starts - 1):
        coarse = torch.randn((1, 1, 8, 8), generator=generator, device=device)
        phase = F.interpolate(coarse, size=phase_shape, mode='bicubic',
                              align_corners=False)[0, 0]
        phase = phase - phase.mean()
        phase = phase / phase.square().mean().sqrt().clamp_min(1e-12)
        # plt.imshow(phase * rms_rad)
        # plt.colorbar()
        # plt.show()
        starts.append(phase * rms_rad)
    return starts


def smoothness(phase):
    """Mean squared difference of neighbouring phasors, invariant to 2*pi."""
    q = torch.exp(1j * phase)
    return ((q[1:] - q[:-1]).abs().square().mean()
            + (q[:, 1:] - q[:, :-1]).abs().square().mean()) / 2


def direct_optimisation(problem, starts, iterations=500, lr=0.03,
                        regularisation_weight=0.0):
    """Optimise the same local phase parameterisation as the generator/model.

    No piston removal: adding a constant only to the local padded phase patch
    changes its phase relative to the field outside that patch.
    """
    if iterations < 0 or regularisation_weight < 0:
        raise ValueError('iterations and regularisation_weight must be nonnegative.')
    runs = []
    for restart, initial in enumerate(starts):
        _sync(problem.device)
        begin = time.perf_counter()
        phase = torch.nn.Parameter(initial.to(problem.device).detach().clone())
        optimiser = torch.optim.Adam([phase], lr=lr)
        best_value, best_phase = float('inf'), None
        history = []
        for step in range(iterations + 1):
            field = problem.field_from_phase(phase)
            data_loss, _, _, _ = problem.evaluate_field(field)
            objective = data_loss + regularisation_weight * smoothness(phase)
            value = objective.detach().item()
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite loss; check target units and scale_val.')
            history.append({'step': step, 'data_loss': data_loss.detach().item(),
                            'objective': value})
            if value < best_value:
                best_value, best_phase = value, phase.detach().clone()
            if step == iterations:
                break
            optimiser.zero_grad()
            objective.backward()
            optimiser.step()
        with torch.no_grad():
            _, mse, intensity, _ = problem.evaluate_field(
                problem.field_from_phase(best_phase)
            )
        _sync(problem.device)
        plt.imshow(best_phase.cpu())
        plt.colorbar()
        plt.show()
        runs.append(Reconstruction(best_phase.cpu(), intensity.cpu(), best_value,
                                   mse.item(), history, time.perf_counter() - begin,
                                   restart, 'local_patch'))
    return min(runs, key=lambda x: x.objective), runs


@torch.no_grad()
def alternating_projections(problem, starts, iterations=500,
                            allow_interpolated_camera=False):
    """GS-style amplitude projections with the supplied reference field.

    Native-grid target: classical amplitude projection. Coarse-grid target:
    requires an EXPLICIT interpolated-amplitude assumption, not an exact
    projection through the original downsampling observation operator.

    Aberration outside the model's local phase extent is held at zero.
    Within that extent phase is free on the native propagation grid.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative.')
    native_shape = problem.base.shape
    amplitude = problem.target.sqrt()
    if amplitude.shape != native_shape:
        if not allow_interpolated_camera:
            raise ValueError(
                'Camera target differs from the propagation grid. Use a native '
                'target or explicitly enable allow_interpolated_camera=True.'
            )
        amplitude = F.interpolate(amplitude[None, None], size=native_shape,
                                  mode='bilinear', align_corners=False)[0, 0]
    # Scale unknown detector gain to the conserved reference-field power.
    amplitude = amplitude * torch.sqrt(
        problem.base.abs().square().sum()
        / amplitude.square().sum().clamp_min(1e-30)
    )
    roi = problem.embed_phase(torch.ones_like(starts[0], device=problem.device)) > 0
    reference_phase = problem.base.angle()
    source_amplitude = problem.base.abs()
    runs = []
    for restart, initial in enumerate(starts):
        _sync(problem.device)
        begin = time.perf_counter()
        field = problem.field_from_phase(initial.to(problem.device))
        print(field)
        print(field.shape)
        _, mse, intensity_, _=problem.evaluate_field(field)
        # plt.imshow(intensity_.cpu())
        # plt.show()
        best_value, best_field = float('inf'), None
        history = []
        for step in range(iterations + 1):
            objective, _, _, camera = problem.evaluate_field(field)
            value = objective.item()
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite loss; check target units and scale_val.')
            history.append({'step': step, 'data_loss': value, 'objective': value})
            if value < best_value:
                best_value, best_field = value, field.clone()
            if step == iterations:
                break
            constrained = amplitude * torch.exp(1j * camera.angle())
            returned = problem.propagate(constrained, reverse=True)
            updated_phase = torch.where(roi, returned.angle(), reference_phase)
            field = source_amplitude * torch.exp(1j * updated_phase)
            _, mse, intensity_, _=problem.evaluate_field(field)
            # plt.imshow(intensity_.cpu())
            # plt.show()
        _, mse, intensity, _ = problem.evaluate_field(best_field)
        
        # Wrapped native-grid aberration, not a local unwrapped phase map.
        aberration = (best_field * problem.base.conj()).angle()
        _sync(problem.device)
        # plt.imshow(aberration.cpu())
        # plt.colorbar()
        # plt.show()
        runs.append(Reconstruction(aberration.cpu(), intensity.cpu(), best_value,
                                   mse.item(), history, time.perf_counter() - begin,
                                   restart, 'native_grid_wrapped'))
    return min(runs, key=lambda x: x.objective), runs

def alternating_projections_(problem, starts, iterations=500,
                            allow_interpolated_camera=False):
    """GS-style amplitude projections with the supplied reference field.

    Native-grid target: classical amplitude projection. Coarse-grid target:
    requires an EXPLICIT interpolated-amplitude assumption, not an exact
    projection through the original downsampling observation operator.

    Aberration outside the model's local phase extent is held at zero.
    Within that extent phase is free on the native propagation grid.
    """
    if iterations < 0:
        raise ValueError('iterations must be nonnegative.')
    native_shape = problem.base.shape
    amplitude = problem.target.sqrt()
    if amplitude.shape != native_shape:
        if not allow_interpolated_camera:
            raise ValueError(
                'Camera target differs from the propagation grid. Use a native '
                'target or explicitly enable allow_interpolated_camera=True.'
            )
        amplitude = F.interpolate(amplitude[None, None], size=native_shape,
                                  mode='bilinear', align_corners=False)[0, 0]
    # Scale unknown detector gain to the conserved reference-field power.
    amplitude = amplitude * torch.sqrt(
        problem.base.abs().square().sum()
        / amplitude.square().sum().clamp_min(1e-30)
    )
    roi = problem.embed_phase(torch.ones_like(starts[0], device=problem.device)) > 0
    reference_phase = problem.base.angle()
    source_amplitude = problem.base.abs()
    runs = []
    for restart, initial in enumerate(starts):
        _sync(problem.device)
        begin = time.perf_counter()
        field = problem.field_from_phase(initial.to(problem.device))
        print(field)
        print(field.shape)
        _, mse, intensity_, _=problem.evaluate_field(field)
        # plt.imshow(intensity_.cpu())
        # plt.show()
        best_value, best_field = float('inf'), None
        history = []
        for step in range(iterations + 1):
            objective, _, _, camera = problem.evaluate_field(field)
            value = objective.item()
            if not np.isfinite(value):
                raise FloatingPointError('Nonfinite loss; check target units and scale_val.')
            history.append({'step': step, 'data_loss': value, 'objective': value})
            if value < best_value:
                best_value, best_field = value, field.clone()
            if step == iterations:
                break
            constrained = amplitude * torch.exp(1j * camera.angle())
            returned = problem.propagate(constrained, reverse=True)
            # Back-propagate from camera
            returned = problem.propagate(constrained, reverse=True)
            
            # Phase difference relative to the fixed base/reference phase
            delta_phase = torch.angle(
                returned * torch.exp(-1j * reference_phase)
            )
            
            # Aberration only exists inside ROI
            delta_phase = torch.where(
                roi,
                delta_phase,
                torch.zeros_like(delta_phase)
            )
            
            # Fixed base phase + recovered aberration
            updated_phase = reference_phase + delta_phase
            
            # Fixed base amplitudef
            field = source_amplitude * torch.exp(1j * updated_phase)
            _, mse, intensity_, _=problem.evaluate_field(field)
            # plt.imshow(intensity_.cpu())
            # plt.show()
        _, mse, intensity, _ = problem.evaluate_field(best_field)
        
        # Wrapped native-grid aberration, not a local unwrapped phase map.
        aberration = (best_field * problem.base.conj()) #.angle()
        
        _sync(problem.device)
        runs.append(Reconstruction(aberration.cpu(), intensity.cpu(), best_value, #aberration.cpu()
                                   mse.item(), history, time.perf_counter() - begin,
                                   restart, 'native_grid_wrapped'))
    return min(runs, key=lambda x: x.objective), runs


def generate_sample(pil, coefficients, WFE, phase_pixels=200, output_pixels=256):
    """Equivalent to ood_laser_2, also retaining the native target and phase.

    coefficients = ZernikeGen(1, n_zernike, seed)[0]. Preserve the original
    coefficient scaling; WFE is a generator scale, not verified RMS WFE.
    """
    import aotools
    from scipy.ndimage import zoom
    coefficients = np.asarray(coefficients).reshape(-1)
    phase = aotools.functions.zernike.phaseFromZernikes(
        coefficients * WFE * 1e-3, phase_pixels, norm='noll'
    )
    phase_tensor = torch.as_tensor(phase, dtype=torch.float32,
                                   device=pil.laser.field.device)
    with torch.no_grad():
        native_intensity = pil.add_phase_ext(phase_tensor).squeeze().cpu().numpy()
    resized_intensity = zoom(native_intensity,
                             output_pixels / native_intensity.shape[0], order=0)
    return {'phase_rad': phase, 'intensity_native': native_intensity,
            'intensity_saved': resized_intensity}


def save_results(path, gs_best, direct_best, gs_runs, direct_runs):
    """Save both differently sampled phase arrays and restart summaries."""
    np.savez_compressed(
        path, gs_phase_native_wrapped=gs_best.phase_rad.numpy(),
        direct_phase_local=direct_best.phase_rad.numpy(),
        gs_intensity=gs_best.intensity.numpy(),
        direct_intensity=direct_best.intensity.numpy(),
        gs_restart_objectives=[r.objective for r in gs_runs],
        direct_restart_objectives=[r.objective for r in direct_runs],
        gs_restart_seconds=[r.elapsed_seconds for r in gs_runs],
        direct_restart_seconds=[r.elapsed_seconds for r in direct_runs],
    )
