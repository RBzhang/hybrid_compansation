r"""Shared metrics (project 11px Gaussian SSIM, [0,1] MSE) with lossless handling."""

from __future__ import annotations

import numpy as np
import torch

from losses import ssim_per_sample


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def metrics_float(pred: np.ndarray, target_u8: np.ndarray, batch: int = 32) -> dict[str, np.ndarray]:
    """pred float [N,H,W] in [0,1]; target uint8 [N,H,W]. MSE=0 -> +inf PSNR."""
    device = _device()
    n = len(pred)
    out = {k: np.empty(n, dtype=np.float64) for k in ("psnr", "ssim", "mse", "mae")}
    with torch.no_grad():
        for start in range(0, n, batch):
            p = torch.from_numpy(np.asarray(pred[start:start + batch], dtype=np.float32)).unsqueeze(1).to(device)
            g = torch.from_numpy(np.asarray(target_u8[start:start + batch], dtype=np.float32)).div_(255.0).unsqueeze(1).to(device)
            err = p - g
            m = err.pow(2).flatten(1).mean(dim=1).double()
            psnr = torch.full_like(m, float("inf"))
            pos = m > 0
            psnr[pos] = -10.0 * torch.log10(m[pos])
            out["mse"][start:start + len(p)] = m.cpu().numpy()
            out["psnr"][start:start + len(p)] = psnr.cpu().numpy()
            out["ssim"][start:start + len(p)] = ssim_per_sample(p, g).cpu().numpy()
            out["mae"][start:start + len(p)] = (255.0 * err.abs().flatten(1).mean(dim=1)).cpu().numpy()
    return out


def metrics_uint8(pred: np.ndarray, target_u8: np.ndarray, batch: int = 32) -> dict[str, np.ndarray]:
    return metrics_float(np.asarray(pred, dtype=np.float32) / 255.0, target_u8, batch)


def aggregate(m: dict[str, np.ndarray], subset: np.ndarray | None = None) -> dict:
    if subset is not None:
        m = {k: np.asarray(v)[subset] for k, v in m.items()}
    mse = np.asarray(m["mse"], dtype=np.float64)
    psnr = np.asarray(m["psnr"], dtype=np.float64)
    finite = np.isfinite(psnr)
    return {
        "frames": int(len(mse)), "n_infinite_psnr": int((~finite).sum()),
        "mean_mse": float(mse.mean()),
        "pooled_psnr": float(-10 * np.log10(mse.mean())) if mse.mean() > 0 else None,
        "psnr_mean_finite": float(psnr[finite].mean()) if finite.any() else None,
        "ssim_mean_allframes": float(np.asarray(m["ssim"], dtype=np.float64).mean()),
        "mae_mean": float(np.asarray(m["mae"], dtype=np.float64).mean()),
        "q25_rate": float(np.mean((psnr >= 25) & (np.asarray(m["ssim"]) >= 0.90))),
        "q30_rate": float(np.mean((psnr >= 30) & (np.asarray(m["ssim"]) >= 0.95))),
    }


def fuse_outputs(S: np.ndarray, P: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Output-layer reliability interpolation ``clip(S + a*(P-S),0,1)``.

    alpha=0 returns SFP and alpha=1 returns PRAF *exactly* (not merely within
    round-off).  ``alpha`` may be scalar, per-frame or broadcastable to the
    image batch; non-finite or out-of-range values are rejected.
    """
    S = np.asarray(S, dtype=np.float32); P = np.asarray(P, dtype=np.float32)
    if S.shape != P.shape:
        raise ValueError("S and P shapes differ")
    a = np.asarray(alpha, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite gate alpha")
    if np.any((a < 0) | (a > 1)):
        raise ValueError("alpha outside [0,1]")
    if a.ndim == 1 and S.ndim == 3 and len(a) == len(S):
        a = a[:, None, None]
    out = np.clip(S + a * (P - S), 0.0, 1.0)
    out = np.where(a == 0, S, out)
    out = np.where(a == 1, P, out)
    return out.astype(np.float32, copy=False)
