from __future__ import annotations

import torch
from torch.nn import functional as F


def charbonnier(prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((prediction - target).pow(2) + eps * eps).mean()


def gradient_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_x = prediction[..., 1:] - prediction[..., :-1]
    pred_y = prediction[..., 1:, :] - prediction[..., :-1, :]
    target_x = target[..., 1:] - target[..., :-1]
    target_y = target[..., 1:, :] - target[..., :-1, :]
    return (pred_x - target_x).abs().mean() + (pred_y - target_y).abs().mean()


def multiscale_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    total = prediction.new_zeros(())
    for scale in (1, 2, 4):
        if scale == 1:
            pred_s, target_s = prediction, target
        else:
            pred_s = torch.nn.functional.avg_pool2d(prediction, scale)
            target_s = torch.nn.functional.avg_pool2d(target, scale)
        total = total + charbonnier(pred_s, target_s)
    return total / 3.0


def _ssim_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Local statistics are numerically unstable in float16 under CUDA
    # autocast, especially for nearly flat patches. Keep the metric/loss in
    # float32 while allowing the restoration network itself to use AMP.
    prediction = prediction.float()
    target = target.float()
    coords = torch.arange(window_size, device=prediction.device, dtype=prediction.dtype)
    coords = coords - (window_size - 1) / 2.0
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    window_2d = kernel[:, None] * kernel[None, :]
    window = window_2d.expand(prediction.shape[1], 1, window_size, window_size)
    pad = window_size // 2
    mu_x = F.conv2d(prediction, window, padding=pad, groups=prediction.shape[1])
    mu_y = F.conv2d(target, window, padding=pad, groups=target.shape[1])
    sigma_x = F.conv2d(prediction * prediction, window, padding=pad, groups=prediction.shape[1]) - mu_x * mu_x
    sigma_y = F.conv2d(target * target, window, padding=pad, groups=target.shape[1]) - mu_y * mu_y
    sigma_xy = F.conv2d(prediction * target, window, padding=pad, groups=prediction.shape[1]) - mu_x * mu_y
    sigma_x = sigma_x.clamp_min(0.0)
    sigma_y = sigma_y.clamp_min(0.0)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    return numerator / denominator.clamp_min(1e-8), (mu_x - mu_y).abs()


def ssim_score(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    score, _ = _ssim_components(prediction, target)
    return score.mean()


def ssim_per_sample(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    score, _ = _ssim_components(prediction, target)
    return score.flatten(1).mean(dim=1)


def ms_ssim_score(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    values = []
    pred, tgt = prediction, target
    for _ in range(3):
        values.append(ssim_score(pred, tgt))
        if min(pred.shape[-2:]) < 16:
            break
        pred = F.avg_pool2d(pred, 2)
        tgt = F.avg_pool2d(tgt, 2)
    return torch.stack(values).mean()


def ms_ssim_per_sample(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    values = []
    pred, tgt = prediction, target
    for _ in range(3):
        values.append(ssim_per_sample(pred, tgt))
        if min(pred.shape[-2:]) < 16:
            break
        pred = F.avg_pool2d(pred, 2)
        tgt = F.avg_pool2d(tgt, 2)
    return torch.stack(values, dim=0).mean(dim=0)


def ssim_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 1.0 - ssim_score(prediction, target)


# Wang et al. (2003) MS-SSIM exponents for the five supported scales.
MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _ssim_parts(
    prediction: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Luminance and contrast-structure terms kept separate for MS-SSIM.

    Kept in float32 for the same numerical reason documented in
    ``_ssim_components``.
    """
    prediction = prediction.float()
    target = target.float()
    coords = torch.arange(window_size, device=prediction.device, dtype=prediction.dtype)
    coords = coords - (window_size - 1) / 2.0
    kernel = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel = kernel / kernel.sum()
    window_2d = kernel[:, None] * kernel[None, :]
    channels = prediction.shape[1]
    window = window_2d.expand(channels, 1, window_size, window_size)
    pad = window_size // 2
    mu_x = F.conv2d(prediction, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target, window, padding=pad, groups=channels)
    sigma_x = F.conv2d(prediction * prediction, window, padding=pad, groups=channels) - mu_x * mu_x
    sigma_y = F.conv2d(target * target, window, padding=pad, groups=channels) - mu_y * mu_y
    sigma_xy = F.conv2d(prediction * target, window, padding=pad, groups=channels) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    luminance = (2 * mu_x * mu_y + c1) / (mu_x * mu_x + mu_y * mu_y + c1).clamp_min(1e-8)
    contrast = (2 * sigma_xy + c2) / (sigma_x.clamp_min(0.0) + sigma_y.clamp_min(0.0) + c2).clamp_min(1e-8)
    return luminance, contrast


def ms_ssim_std_per_sample(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: tuple[float, ...] = MS_SSIM_WEIGHTS,
) -> torch.Tensor:
    """Standard MS-SSIM (weighted geometric mean) computed per sample.

    Scales are truncated when the next level would be smaller than the 11-pixel
    SSIM window, and the remaining exponents are renormalised. The legacy
    ``ms_ssim_per_sample`` (arithmetic mean of three scales) is kept unchanged
    so previously reported numbers stay reproducible.
    """
    pred, tgt = prediction.float(), target.float()
    luminance_values: list[torch.Tensor] = []
    contrast_values: list[torch.Tensor] = []
    for index in range(len(weights)):
        luminance, contrast = _ssim_parts(pred, tgt)
        luminance_values.append(luminance.flatten(1).mean(dim=1))
        contrast_values.append(contrast.flatten(1).mean(dim=1))
        if min(pred.shape[-2:]) // 2 < 11:
            break
        pred = F.avg_pool2d(pred, 2)
        tgt = F.avg_pool2d(tgt, 2)
    used = len(luminance_values)
    w = [value / sum(weights[:used]) for value in weights[:used]]
    score = luminance_values[-1].clamp_min(1e-6) ** w[-1]
    for index in range(used):
        score = score * contrast_values[index].clamp_min(1e-6) ** w[index]
    return score


def uncertainty_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    uncertainty: torch.Tensor,
) -> torch.Tensor:
    error = (prediction - target).abs().detach()
    log_variance = torch.log(uncertainty.clamp_min(1e-4))
    return (torch.exp(-log_variance) * error + log_variance).mean()


def restoration_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    use_uncertainty: bool = False,
    ssim_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    rec = charbonnier(output["restored"], target)
    grad = gradient_loss(output["restored"], target)
    multi = multiscale_loss(output["restored"], target)
    total = rec + 0.10 * grad + 0.10 * multi
    # Keep SSIM as a reported metric first. Its float32 implementation is
    # stable, but adding it to the first corrected training run changes the
    # optimization scale substantially; the baseline loss remains the proven
    # Charbonnier + gradient + multiscale objective.
    ssim = ssim_loss(output["restored"], target)
    if ssim_weight:
        # Optional SSIM term. Off by default: the first corrected training runs
        # used the pure Charbonnier+gradient+multiscale objective. Enabling it
        # is how the "SSIM is the binding acceptance gate" experiments test
        # whether the structural metric can be traded against pixel fidelity.
        total = total + ssim_weight * ssim
    values = {"loss": total, "rec": rec, "gradient": grad, "multiscale": multi, "ssim": ssim}
    if use_uncertainty and "uncertainty" in output:
        unc = uncertainty_loss(output["restored"], target, output["uncertainty"])
        total = total + 0.05 * unc
        values["uncertainty"] = unc
        values["loss"] = total
    return values
