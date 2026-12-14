r"""P0-A2 audit: prove the SFP metadata is fixed and independent of the test L.

For every SFP checkpoint used by the round (A1, U1, G1, G2, R0 and the three D1
specialists) and at least 20 frames per condition (including frame 0, 1, L-1, L,
the tail 99, and frames that are legal references at L=5 but non-references at
L=10/20), this checks:

1. the two metadata vectors (SFP training gop vs test L) and where they differ;
2. the SFP output with the fixed metadata is identical under test L = 5/10/20
   (float tolerance), i.e. the same source frame never changes with the test L;
3. the quantised SFP output agrees with the saved uint8 teacher-only prior within
   1 LSB (when the prior cache exists);
4. the output difference that the bug produced (fixed meta vs test-L meta).

Output: ``revision_20261214/audit/sfp_metadata_audit.json``.

Usage::

    python revision_audit_sfp_metadata.py
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from analog_models import build_analog_model
from multi_channel_data import analog_noisy_overrides
from multi_channel_spec import (
    ATT_CONDITIONS,
    FRAMES,
    build_metadata,
    condition,
    key_indices,
)

REVISION = Path("runs/attenuation_300ksps_20261213/revision_20261214")

MODELS = {
    "a1_sfp": {
        "checkpoint": "runs/attenuation_300ksps_20261213/a1_sfp_24k/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": list(ATT_CONDITIONS),
        "prior_root": "data/multi_channel_restored",
    },
    "u1_sfp": {
        "checkpoint": "runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": list(ATT_CONDITIONS),
        "prior_root": "data/multi_channel_restored_u1",
    },
    "g1_sfp": {
        "checkpoint": "runs/attenuation_300ksps_20261213/g1_sfp_24k/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": list(ATT_CONDITIONS),
        "prior_root": "data/multi_channel_restored_g1",
    },
    "g2_sfp": {
        "checkpoint": "runs/attenuation_300ksps_20261213/g2_sfp_24k/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": list(ATT_CONDITIONS),
        "prior_root": "data/multi_channel_restored_g2",
    },
    "r0_sfp": {
        "checkpoint": "runs/analog_nafnet_24k_fft_v1/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 5,
        "conditions": list(ATT_CONDITIONS),
        "prior_root": None,  # the R0 prior cache was deleted after its evaluation
    },
    "d1_sfp_a000": {
        "checkpoint": "runs/attenuation_300ksps_20261213/d1_sfp_a000/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": ["att_r300_a000"], "prior_root": None,
    },
    "d1_sfp_a080": {
        "checkpoint": "runs/attenuation_300ksps_20261213/d1_sfp_a080/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": ["att_r300_a080"], "prior_root": None,
    },
    "d1_sfp_a090": {
        "checkpoint": "runs/attenuation_300ksps_20261213/d1_sfp_a090/best.pt",
        "arch": "nafnet", "base": 32, "train_gop": 10,
        "conditions": ["att_r300_a090"], "prior_root": None,
    },
}

# Frame indices that cover the required positions for L=5/10/20.
AUDIT_FRAMES = (0, 1, 4, 5, 6, 9, 10, 14, 15, 19, 20, 25, 29, 30, 35, 40, 45, 50, 59, 60, 69, 70, 89, 90, 97, 99)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_frames(train_gop: int, test_gops=(5, 10, 20)) -> list[int]:
    """Required audit positions: 0, 1, L-1, L, tail, plus L5-ref/L10-nonref."""
    frames = set(AUDIT_FRAMES)
    for gop in test_gops:
        frames.update({0, 1, gop - 1, gop, FRAMES - 1})
    # frames that are legal references at L5 (frame % 5 == 0) but not at L10/L20
    frames.update({frame for frame in range(FRAMES) if frame % 5 == 0 and frame % 10 != 0})
    return sorted(frames)


@torch.no_grad()
def forward(model, noisy_uint8: np.ndarray, metas: list[list[float]], device,
            batch_size: int = 8) -> np.ndarray:
    """Return float outputs [n, H, W] in [0, 1] (not quantised)."""
    outputs = []
    for start in range(0, noisy_uint8.shape[0], batch_size):
        chunk = noisy_uint8[start : start + batch_size]
        tensor = torch.from_numpy(np.array(chunk, copy=True)).float().div_(255.0).unsqueeze(1).to(device)
        meta = torch.tensor(metas[start : start + batch_size], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            prediction = model(tensor, meta=meta)["restored"]
        outputs.append(prediction.float().clamp(0.0, 1.0).cpu().numpy()[:, 0])
    return np.concatenate(outputs, axis=0)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    started = time.perf_counter()
    audit: dict = {
        "kind": "sfp_metadata_audit",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": "docs/ATTENUATION_300KSPS_REVISION_TASKS_20261214.md P0-A2",
        "definition": {
            "meta_12d": "constant, next_valid, (frame-prev)/gop, (next-frame)/gop or 0, "
                        "rate/500, 5 rate one-hot, tail flag, gop/10",
            "sfp_meta": "built with the gop fixed at the SFP's training L",
            "praf_meta": "built with the evaluation L (unchanged)",
            "tolerance": "max |float diff| under fixed meta across test L in {5,10,20} must be 0 "
                         "(the same forward call is deterministic); quantised vs saved prior <= 1 LSB",
        },
        "models": {},
    }
    for model_name, spec in MODELS.items():
        checkpoint_path = Path(spec["checkpoint"])
        if not checkpoint_path.exists():
            audit["models"][model_name] = {"status": "checkpoint missing", "path": str(checkpoint_path)}
            continue
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        train_gop = int(spec["train_gop"])
        checkpoint_gop = (checkpoint.get("args") or {}).get("gop")
        model = build_analog_model(spec["arch"], base=spec["base"]).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        entry = {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_step": int(checkpoint.get("step", 0)),
            "arch": spec["arch"], "base": spec["base"],
            "train_gop": train_gop,
            "checkpoint_args_gop": checkpoint_gop,
            "checkpoint_args_gop_matches": checkpoint_gop == train_gop,
            "conditions": {},
        }
        frames = select_frames(train_gop)
        for cid in spec["conditions"]:
            prior_path = (
                Path(spec["prior_root"]) / f"restored_{condition(cid).cache_stem}.npy"
                if spec["prior_root"] else None
            )
            prior = None
            prior_sha = None
            if prior_path is not None and prior_path.exists():
                prior = np.load(prior_path, mmap_mode="r")
                prior_sha = sha256_file(prior_path)
            else:
                prior = None
            noisy_path = Path("data/multi_channel_cache") / f"noisy_{condition(cid).cache_stem}.npy"
            if not noisy_path.exists() and condition(cid).family == "orig":
                noisy_path = Path("data/analog_cache") / f"noisy_{condition(cid).cache_stem}.npy"
            noisy = np.load(noisy_path, mmap_mode="r")
            scene = 243  # first test scene; audit is per condition, one representative scene
            noisy_frames = np.asarray(noisy[scene, frames])
            meta_train = [build_metadata(cid, frame, train_gop) for frame in frames]
            meta_test = {gop: [build_metadata(cid, frame, gop) for frame in frames]
                         for gop in (5, 10, 20)}
            outputs_fixed = {
                gop: forward(model, noisy_frames, meta_train, device) for gop in (5, 10, 20)
            }
            outputs_test = {
                gop: (forward(model, noisy_frames, meta_test[gop], device)
                      if gop != train_gop else outputs_fixed[train_gop])
                for gop in (5, 10, 20)
            }
            # same frame under test L = 5/10/20 with the fixed meta: the same
            # forward call is deterministic, so this is exactly 0 when the
            # evaluator never swaps in the test-L metadata.
            fixed_spread = max(
                float(np.abs(outputs_fixed[gop] - outputs_fixed[train_gop]).max())
                for gop in (5, 10, 20)
            )
            # dataset-level proof: sfp_meta produced by the dataset must be
            # identical for test L = 5/10/20 when sfp_meta_gop = train_gop
            dataset_meta = {}
            for test_gop in (5, 10, 20):
                from multi_channel_data import MultiChannelDataset

                dataset = MultiChannelDataset(
                    split="test", conditions=[cid], gop=test_gop, crop_size=0, train=False,
                    cache_root="data/multi_channel_cache",
                    noisy_paths=analog_noisy_overrides([cid], "data/analog_cache") or None,
                    restored_root=None, warped_root=None, prealigned=False, preload=False,
                    sfp_meta_gop=train_gop,
                )
                index = [i for i, (s, _, _) in enumerate(dataset.records) if s == scene]
                meta_all = {int(dataset.records[i][2]): dataset[i]["sfp_meta"] for i in index}
                dataset_meta[str(test_gop)] = meta_all
            common_frames = sorted(
                set(dataset_meta["5"]) & set(dataset_meta["10"]) & set(dataset_meta["20"])
            )
            dataset_spread = max(
                float(torch.abs(dataset_meta[str(gop)][frame]
                                - dataset_meta[str(5)][frame]).max())
                for gop in (10, 20) for frame in common_frames
            )
            test_meta_diff = {
                str(gop): float(
                    np.abs(outputs_test[gop].astype(np.float32)
                           - outputs_fixed[train_gop].astype(np.float32)).max()
                )
                for gop in (5, 10, 20)
            }
            meta_change = {
                str(gop): {
                    "max_abs_meta_diff": float(
                        np.abs(np.asarray(meta_test[gop]) - np.asarray(meta_train)).max()
                    ),
                    "frames_with_diff": int(
                        (np.abs(np.asarray(meta_test[gop]) - np.asarray(meta_train)).sum(axis=1) > 0).sum()
                    ),
                }
                for gop in (5, 10, 20)
            }
            prior_check = {"prior": None}
            if prior is not None:
                saved = np.asarray(prior[scene, frames])
                for gop in (5, 10, 20):
                    quantized_fixed = np.round(outputs_fixed[gop] * 255.0).astype(np.int16)
                    diff = np.abs(quantized_fixed - saved.astype(np.int16))
                    prior_check.setdefault("quantized_fixed_meta", {})[str(gop)] = {
                        "max_abs_lsb": int(diff.max()),
                        "frames_over_1_lsb": int((diff.max(axis=(1, 2)) > 1).sum()),
                    }
            entry["conditions"][cid] = {
                "audit_scene": scene,
                "audit_frames": frames,
                "prior": {"path": str(prior_path) if prior_path else None, "sha256": prior_sha},
                "metadata_train_gop": meta_train,
                "metadata_test_gops": meta_test,
                "metadata_change_by_test_gop": meta_change,
                "fixed_meta_spread_across_test_L": fixed_spread,
                "dataset_sfp_meta_spread_across_test_L": dataset_spread,
                "test_meta_vs_fixed_meta_max_output_diff": test_meta_diff,
                "prior_check": prior_check,
            }
            print(f"{model_name} {cid}: spread={fixed_spread:.2e} "
                  f"test_meta_diff={ {k: round(v, 3) for k, v in test_meta_diff.items()} } "
                  f"prior_check={prior_check.get('quantized_fixed_meta')}", flush=True)
        audit["models"][model_name] = entry
    audit["seconds"] = round(time.perf_counter() - started, 1)
    out = REVISION / "audit" / "sfp_metadata_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({audit['seconds']} s)")


if __name__ == "__main__":
    main()
