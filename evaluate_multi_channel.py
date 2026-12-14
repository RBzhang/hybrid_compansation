r"""Evaluation for the multi-channel protocol (§5 of the 2026-12-13 task book).

One pass per ``(condition, L)`` evaluates Raw / SFP / PRAF on **exactly the same
frames**, so every paired comparison is same-frame by construction, and dumps a
per-frame record that carries the provenance the audit requires:

* target identity: ``condition_id``, ``split``, ``scene``, ``frame``, the L used;
* reference identity: for each neighbour slot the source frame position and
  whether it was substituted by that L's digital Key, plus the prev/next Key
  indices and ``next_valid``;
* prior source: the teacher-only cache file the prior came from;
* per-frame PSNR / SSIM / MSE / MAE and the joint gate values Q25 / Q30.

Aggregates are written per condition (the condition is the unit of the
condition-equal protocol), and the per-frame dump is what the paired bootstrap
and the full-video composition are computed from -- never the mean of means.

Examples::

    # SFP + PRAF on the five attenuation conditions at L=10, test split
    python evaluate_multi_channel.py --split test --gop 10 `
        --sfp-checkpoint runs/attenuation_300ksps_20261213/a1_sfp/best_ema.pt `
        --praf-checkpoint runs/attenuation_300ksps_20261213/a1_praf/best_ema.pt `
        --samples-out runs/attenuation_300ksps_20261213/metrics/l10_a1.csv.gz `
        --out runs/attenuation_300ksps_20261213/metrics/l10_a1_summary.json

    # full-video system row: SFP on all 100 frames (reference positions included)
    python evaluate_multi_channel.py --split test --gop 10 --include-keys `
        --methods sfp --sfp-checkpoint ... --samples-out ... --out ...
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from analog_models import build_analog_model, count_parameters
from losses import ms_ssim_std_per_sample, ssim_per_sample
from multi_channel_data import MultiChannelDataset, analog_noisy_overrides, multi_channel_collate
from multi_channel_spec import ATT_CONDITIONS, ATT_CAPTURE_ID, CONDITIONS, condition, key_indices

PER_FRAME_COLUMNS = [
    "condition_id", "family", "pixel_rate_ksps", "attenuation_db", "capture_id",
    "split", "scene", "frame", "gop", "include_keys", "target_is_key",
    "prev_key", "next_key", "next_valid", "neighbour_positions",
    "neighbour_key_substituted", "key_sources", "method", "sfp_meta_gop",
    "psnr", "ssim", "mse", "mae", "q25", "q30",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--conditions", default="", help="default = five att_r300_* conditions")
    parser.add_argument("--gop", type=int, default=10, help="L: Key density used at evaluation time")
    parser.add_argument("--neighbors", default="-3,-2,-1,1,2,3")
    parser.add_argument("--methods", default="raw,sfp,praf")
    parser.add_argument("--sfp-checkpoint", default=None)
    parser.add_argument("--sfp-meta-gop", type=int, default=None,
                        help="L of the metadata the SFP was trained with; inferred from the "
                             "checkpoint args / prior summary when omitted (never the test L)")
    parser.add_argument("--scene-list", default="",
                        help="test-scene cache mode: comma-separated global scene ids, in "
                             "the order the arrays hold them")
    parser.add_argument("--praf-checkpoint", default=None)
    parser.add_argument("--sfp-base", type=int, default=32)
    parser.add_argument("--praf-base", type=int, default=64)
    parser.add_argument("--sfp-arch", default="nafnet")
    parser.add_argument("--praf-arch", default="burstk")
    parser.add_argument("--include-keys", action="store_true",
                        help="evaluate all 100 frames (SFP full-video row); PRAF is skipped")
    parser.add_argument("--ref-mode", default="normal",
                        choices=("normal", "off", "keys-off", "neighbors-off", "self"))
    parser.add_argument("--cache-root", default="data/multi_channel_cache")
    parser.add_argument("--analog-cache-root", default="data/analog_cache",
                        help="where the historical rate arrays live (noisy_<rate>.npy)")
    parser.add_argument("--restored-root", default="data/multi_channel_restored")
    parser.add_argument("--warped-root", default="data/multi_channel_warped")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-out", default=None, help="per-frame CSV (gzip) output")
    parser.add_argument("--out", required=True, help="per-condition summary JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-scenes", type=int, default=0, help="smoke test: first N scenes")
    return parser.parse_args()


def load_model(checkpoint_path: str, arch: str, base: int, num_neighbors: int, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if arch in ("burst", "burstk"):
        model = build_analog_model(
            arch, base=base, num_neighbors=num_neighbors,
            num_keys=2 if arch == "burstk" else 0,
        ).to(device)
    else:
        model = build_analog_model(arch, base=base).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    info = {
        "path": str(checkpoint_path),
        "sha256": _sha256(checkpoint_path),
        "arch": arch,
        "base": base,
        "params_m": round(count_parameters(model) / 1e6, 3),
        "step": int(checkpoint.get("step", 0)),
        "weight": "ema" if checkpoint.get("ema") else "raw",
        "best_val_psnr": checkpoint.get("best_val_psnr"),
        "selection_metric": checkpoint.get("selection_metric"),
        "train_conditions": checkpoint.get("train_conditions"),
        "warm_start": checkpoint.get("warm_start"),
        "train_gop": (checkpoint.get("args") or {}).get("gop"),
    }
    return model, info


def _sha256(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sobel_magnitude(image: torch.Tensor) -> torch.Tensor:
    from torch.nn import functional as F

    kernel = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=image.device, dtype=image.dtype,
    ).view(1, 1, 3, 3)
    return torch.sqrt(
        F.conv2d(image, kernel, padding=1).pow(2)
        + F.conv2d(image, kernel.transpose(-1, -2), padding=1).pow(2) + 1e-12
    )


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p5": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def reference_identity(condition_id: str, frame: int, gop: int, offsets: tuple[int, ...]) -> dict:
    """Which source frame each neighbour slot reads, and the Key slots used."""
    prev_key, next_key, next_valid = key_indices(frame, gop)
    positions = [int(min(max(frame + offset, 0), 99)) for offset in offsets]
    key_slots = {prev_key: 0, next_key: 1}
    substituted = [position in key_slots for position in positions]
    return {
        "prev_key": prev_key,
        "next_key": next_key,
        "next_valid": next_valid,
        "neighbour_positions": ";".join(str(position) for position in positions),
        "neighbour_key_substituted": ";".join("1" if flag else "0" for flag in substituted),
        "key_sources": f"{prev_key};{next_key}",
        "target_is_key": 1 if frame % gop == 0 else 0,
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
    offsets = tuple(int(part) for part in args.neighbors.split(",") if part.strip())
    conditions = tuple(part.strip() for part in args.conditions.split(",") if part.strip())
    conditions = conditions or ATT_CONDITIONS
    need_refs = "praf" in methods
    if "sfp" in methods and not args.sfp_checkpoint:
        raise ValueError("--methods sfp needs --sfp-checkpoint")
    if "praf" in methods and not args.praf_checkpoint:
        raise ValueError("--methods praf needs --praf-checkpoint")
    if args.include_keys and need_refs:
        raise ValueError("--include-keys is SFP-only: Key frames are GT by definition and the "
                         "Hybrid full-video row is composed from the non-key dump")

    sfp_model = sfp_info = praf_model = praf_info = None
    if "sfp" in methods:
        sfp_model, sfp_info = load_model(args.sfp_checkpoint, args.sfp_arch, args.sfp_base, 0, device)
    if need_refs:
        praf_model, praf_info = load_model(
            args.praf_checkpoint, args.praf_arch, args.praf_base, len(offsets), device
        )
    sfp_meta_gop = None
    if "sfp" in methods:
        candidates = {}
        if sfp_info.get("train_gop"):
            candidates["checkpoint args gop"] = int(sfp_info["train_gop"])
        prior_summary = Path(args.restored_root) / "summary.json"
        if prior_summary.exists() and not args.include_keys:
            try:
                summary = json.loads(prior_summary.read_text(encoding="utf-8"))
                # only trust the prior summary when it was built by *this* SFP
                if (summary.get("checkpoint_sha256") == sfp_info.get("sha256")
                        and summary.get("gop_for_metadata") is not None):
                    candidates["prior summary gop_for_metadata"] = int(
                        summary["gop_for_metadata"]
                    )
            except Exception:  # noqa: BLE001
                pass
        if args.sfp_meta_gop is not None:
            sfp_meta_gop = int(args.sfp_meta_gop)
            conflicting = {
                source: value for source, value in candidates.items() if value != sfp_meta_gop
            }
            if conflicting:
                raise SystemExit(
                    f"--sfp-meta-gop {sfp_meta_gop} conflicts with {conflicting}"
                )
        else:
            if len(set(candidates.values())) > 1:
                raise SystemExit(
                    "the SFP metadata gop is inconsistent across sources: "
                    f"{candidates}; pass --sfp-meta-gop explicitly"
                )
            if not candidates:
                raise SystemExit(
                    "cannot determine the SFP metadata gop: the checkpoint has no args.gop "
                    "and no prior summary was found; pass --sfp-meta-gop explicitly "
                    "(never default to the test L)"
                )
            sfp_meta_gop = next(iter(candidates.values()))
        sfp_info["sfp_meta_gop"] = sfp_meta_gop
    scene_list = tuple(
        int(part) for part in args.scene_list.split(",") if part.strip()
    ) or None

    started = time.perf_counter()
    result = {
        "kind": "multi_channel_eval",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "split": args.split,
        "gop": args.gop,
        "offsets": list(offsets),
        "include_keys": bool(args.include_keys),
        "ref_mode": args.ref_mode,
        "methods": list(methods),
        "models": {"sfp": sfp_info, "praf": praf_info},
        "sfp_meta_gop": sfp_meta_gop,
        "scene_list": list(scene_list) if scene_list else None,
        "metric_protocol": {
            "psnr": "per-frame PSNR mean (0-255 MSE); pooled PSNR is reported separately",
            "ssim": "11-pixel Gaussian window, sigma 1.5, data range [0,1]",
            "q25": "PSNR >= 25 dB and SSIM >= 0.90",
            "q30": "PSNR >= 30 dB and SSIM >= 0.95",
            "mse": "[0,1] normalised",
        },
        "conditions": {},
    }
    if args.samples_out:
        Path(args.samples_out).parent.mkdir(parents=True, exist_ok=True)
    samples_handle = (
        gzip.open(args.samples_out, "wt", encoding="utf-8", newline="") if args.samples_out else None
    )
    if samples_handle is not None:
        csv.writer(samples_handle).writerow(PER_FRAME_COLUMNS)

    try:
        for condition_id in conditions:
            spec = condition(condition_id)
            dataset = MultiChannelDataset(
                split=args.split,
                conditions=[condition_id],
                gop=args.gop,
                crop_size=0,
                train=False,
                cache_root=args.cache_root,
                noisy_paths=analog_noisy_overrides([condition_id], args.analog_cache_root) or None,
                restored_root=args.restored_root if need_refs else None,
                warped_root=args.warped_root if need_refs else None,
                neighbor_offsets=offsets,
                prealigned=need_refs,
                include_keys=bool(args.include_keys),
                preload=False,
                sfp_meta_gop=sfp_meta_gop,
                scene_list=scene_list,
            )
            if args.limit_scenes:
                scenes = sorted({record[0] for record in dataset.records})[: args.limit_scenes]
                dataset.records = [record for record in dataset.records if record[0] in scenes]
            loader = DataLoader(
                dataset, batch_size=args.batch_size, shuffle=False,
                num_workers=0, pin_memory=True, collate_fn=multi_channel_collate,
            )
            collected: dict[str, dict[str, list]] = {
                method: {"psnr": [], "ssim": [], "mse": [], "mae": [],
                         "grad_corr": [], "hf_ratio": [], "input_psnr": []}
                for method in methods
            }
            rows: list[list] = []
            with torch.no_grad():
                for batch in loader:
                    noisy = batch["noisy"].to(device).float().div_(255.0)
                    clean = batch["clean"].to(device).float().div_(255.0)
                    meta = batch["meta"].to(device)
                    sfp_meta = (
                        batch["sfp_meta"].to(device) if "sfp_meta" in batch else meta
                    )
                    prior = (
                        batch["prior"].to(device).float().div_(255.0) if need_refs else None
                    )
                    neighbors = (
                        batch["neighbors"].to(device).float().div_(255.0) if need_refs else None
                    )
                    keys = (
                        batch["keys"].to(device).float().div_(255.0)
                        if need_refs and batch["keys"] is not None else None
                    )
                    if need_refs:
                        if args.ref_mode == "self":
                            oracle = clean.unsqueeze(1)
                            neighbors = oracle.expand(-1, neighbors.shape[1], -1, -1, -1)
                            keys = oracle.expand(-1, keys.shape[1], -1, -1, -1)
                        if args.ref_mode in ("off", "keys-off") and keys is not None:
                            keys = noisy.unsqueeze(1).expand(-1, keys.shape[1], -1, -1, -1)
                        if args.ref_mode in ("off", "neighbors-off") and neighbors is not None:
                            neighbors = noisy.unsqueeze(1).expand(
                                -1, neighbors.shape[1], -1, -1, -1
                            )
                    outputs: dict[str, torch.Tensor] = {}
                    if "raw" in methods:
                        outputs["raw"] = noisy
                    if "sfp" in methods:
                        with torch.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=device.type == "cuda"):
                            outputs["sfp"] = sfp_model(noisy, meta=sfp_meta)["restored"]
                    if "praf" in methods:
                        with torch.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=device.type == "cuda"):
                            outputs["praf"] = praf_model(
                                noisy, neighbors, keys, meta, prior=prior
                            )["restored"]
                    grad_clean = sobel_magnitude(clean)
                    high_clean = (clean - torch.nn.functional.avg_pool2d(clean, 5, 1, 2)).flatten(1).std(dim=1)
                    per_method_values: dict[str, dict[str, torch.Tensor]] = {}
                    for method in methods:
                        prediction = outputs[method].float().clamp(0.0, 1.0)
                        error = prediction - clean
                        mse = error.pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                        per_method_values[method] = {
                            "psnr": 10.0 * torch.log10(1.0 / mse),
                            "ssim": ssim_per_sample(prediction, clean),
                            "mse": mse,
                            "mae": 255.0 * error.abs().flatten(1).mean(dim=1),
                            "grad_corr": (
                                (sobel_magnitude(prediction) * grad_clean).flatten(1).sum(dim=1)
                                / (
                                    sobel_magnitude(prediction).flatten(1).norm(dim=1)
                                    * grad_clean.flatten(1).norm(dim=1)
                                ).clamp_min(1e-8)
                            ),
                            "hf_ratio": (
                                (prediction - torch.nn.functional.avg_pool2d(prediction, 5, 1, 2))
                                .flatten(1).std(dim=1) / high_clean.clamp_min(1e-6)
                            ),
                        }
                    input_mse = (noisy - clean).pow(2).flatten(1).mean(dim=1).clamp_min(1e-10)
                    input_psnr = (10.0 * torch.log10(1.0 / input_mse)).cpu().tolist()
                    for index, frame in enumerate(batch["frame"]):
                        identity = reference_identity(
                            condition_id, int(frame), args.gop, offsets
                        )
                        for method in methods:
                            values = per_method_values[method]
                            psnr = float(values["psnr"][index])
                            ssim = float(values["ssim"][index])
                            collected[method]["psnr"].append(psnr)
                            collected[method]["ssim"].append(ssim)
                            collected[method]["mse"].append(float(values["mse"][index]))
                            collected[method]["mae"].append(float(values["mae"][index]))
                            collected[method]["grad_corr"].append(float(values["grad_corr"][index]))
                            collected[method]["hf_ratio"].append(float(values["hf_ratio"][index]))
                            collected[method]["input_psnr"].append(float(input_psnr[index]))
                            if samples_handle is not None:
                                rows.append([
                                    condition_id, spec.family, spec.pixel_rate_ksps,
                                    "" if spec.attenuation_db is None else spec.attenuation_db,
                                    spec.capture_id, args.split, batch["scene"][index],
                                    int(frame), args.gop, int(bool(args.include_keys)),
                                    identity["target_is_key"], identity["prev_key"],
                                    identity["next_key"], identity["next_valid"],
                                    identity["neighbour_positions"],
                                    identity["neighbour_key_substituted"],
                                    identity["key_sources"], method,
                                    "" if sfp_meta_gop is None else sfp_meta_gop,
                                    round(psnr, 6), round(ssim, 6),
                                    round(float(values["mse"][index]), 10),
                                    round(float(values["mae"][index]), 6),
                                    int(psnr >= 25 and ssim >= 0.90),
                                    int(psnr >= 30 and ssim >= 0.95),
                                ])
            if samples_handle is not None:
                writer = csv.writer(samples_handle)
                writer.writerows(rows)

            entry: dict = {
                "family": spec.family,
                "pixel_rate_ksps": spec.pixel_rate_ksps,
                "attenuation_db": spec.attenuation_db,
                "capture_id": spec.capture_id,
                "frames": len(dataset),
                "methods": {},
            }
            for method in methods:
                data = {key: np.asarray(values) for key, values in collected[method].items()}
                psnr, ssim = data["psnr"], data["ssim"]
                entry["methods"][method] = {
                    "count": int(psnr.size),
                    "psnr": summarize(psnr),
                    "ssim": summarize(ssim),
                    "mse": {"mean": float(data["mse"].mean())},
                    "mae_255": {"mean": float(data["mae"].mean())},
                    "grad_corr": {"mean": float(data["grad_corr"].mean())},
                    "hf_ratio": {"mean": float(data["hf_ratio"].mean())},
                    "input_psnr": summarize(data["input_psnr"]),
                    "pooled_psnr_from_mse": float(10.0 * np.log10(1.0 / data["mse"].mean())),
                    "acceptance": {
                        "q25_rate": float(((psnr >= 25) & (ssim >= 0.90)).mean()),
                        "q30_rate": float(((psnr >= 30) & (ssim >= 0.95)).mean()),
                        "worse_than_input_rate": float((psnr < data["input_psnr"]).mean()),
                    },
                }
            result["conditions"][condition_id] = entry
            print(
                f"{condition_id}: n={entry['frames']} "
                + "  ".join(
                    f"{method}={entry['methods'][method]['psnr']['mean']:.3f} dB "
                    f"(Q25 {entry['methods'][method]['acceptance']['q25_rate']:.1%})"
                    for method in methods
                ),
                flush=True,
            )
    finally:
        if samples_handle is not None:
            samples_handle.close()

    # condition-equal aggregate (the reporting unit of the protocol)
    result["condition_equal"] = {}
    for method in methods:
        entries = [
            condition_entry["methods"][method]["psnr"]["mean"]
            for condition_entry in result["conditions"].values()
            if method in condition_entry["methods"]
        ]
        if entries:
            result["condition_equal"][method] = {
                "conditions": len(entries),
                "psnr_mean": float(np.mean(entries)),
                "per_condition": {
                    cid: condition_entry["methods"][method]["psnr"]["mean"]
                    for cid, condition_entry in result["conditions"].items()
                    if method in condition_entry["methods"]
                },
            }
    if "praf" in methods and "sfp" in methods:
        result["condition_equal"]["praf_minus_sfp_db"] = float(
            result["condition_equal"]["praf"]["psnr_mean"]
            - result["condition_equal"]["sfp"]["psnr_mean"]
        )
    result["seconds"] = round(time.perf_counter() - started, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out": args.out,
        "condition_equal": {method: round(value["psnr_mean"], 3)
                            for method, value in result["condition_equal"].items()
                            if isinstance(value, dict)},
        "praf_minus_sfp_db": result["condition_equal"].get("praf_minus_sfp_db"),
        "seconds": result["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()

