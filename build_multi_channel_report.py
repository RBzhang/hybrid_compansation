r"""Tables and figures for the 300 kSPS attenuation report.

Consumes the per-frame dumps and the summary JSONs produced by
``evaluate_multi_channel.py`` / ``paired_multi_channel.py`` /
``build_multi_channel_systems.py`` / ``reference_only_multi_channel.py`` and
writes:

    metrics/per_condition.csv      condition x method x (L, tag): PSNR/SSIM/gates + scene-cluster CI
    metrics/paired_ci.csv         every paired comparison that was run
    metrics/full_video.csv        the four system rows per condition and L
    figures/F-AT*.pdf/png         numeric x-axis A, separate measured conditions
    figures/captions.md           caption drafts with the statistical unit

Scene-cluster CIs are recomputed here from the per-frame dump: the resampling
unit is the test scene, never the frame or the condition, and the same scene
indices are used inside a comparison.

Run::

    python build_multi_channel_report.py --manifest runs/attenuation_300ksps_20261213/report_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 20261213
BOOTSTRAP = 2000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", default="runs/attenuation_300ksps_20261213")
    return parser.parse_args()


def load_dump(path: Path, gop: int | None = None) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """dump[tag][condition][method] -> arrays over frames (psnr, ssim, mse, q25, q30, scene)."""
    collected: dict[str, dict[str, dict[str, list]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if gop is not None and int(row["gop"]) != gop:
                continue
            bucket = collected[row["condition_id"]][row["method"]]
            bucket["psnr"].append(float(row["psnr"]))
            bucket["ssim"].append(float(row["ssim"]))
            bucket["mse"].append(float(row["mse"]))
            bucket["q25"].append(float(row["q25"]))
            bucket["q30"].append(float(row["q30"]))
            bucket["scene"].append(int(row["scene"]))
    result: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for condition_id, methods in collected.items():
        result[condition_id] = {
            method: {key: np.asarray(values) for key, values in arrays.items()}
            for method, arrays in methods.items()
        }
    return result


def scene_cluster_ci(values: np.ndarray, scenes: np.ndarray, iterations: int = BOOTSTRAP,
                     seed: int = SEED) -> tuple[float, float]:
    unique = np.unique(scenes)
    index = {scene: np.where(scenes == scene)[0] for scene in unique}
    rng = np.random.default_rng(seed)
    means = np.empty(iterations)
    for iteration in range(iterations):
        draw = rng.integers(0, len(unique), size=len(unique))
        picked = np.concatenate([index[unique[position]] for position in draw])
        means[iteration] = values[picked].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def scene_cluster_delta(values_a: np.ndarray, values_b: np.ndarray, scenes: np.ndarray,
                        iterations: int = BOOTSTRAP, seed: int = SEED) -> tuple[float, float]:
    unique = np.unique(scenes)
    index = {scene: np.where(scenes == scene)[0] for scene in unique}
    rng = np.random.default_rng(seed)
    delta = values_a - values_b
    means = np.empty(iterations)
    for iteration in range(iterations):
        draw = rng.integers(0, len(unique), size=len(unique))
        picked = np.concatenate([index[unique[position]] for position in draw])
        means[iteration] = delta[picked].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def attenuation_of(condition_id: str) -> float | None:
    if "_a" not in condition_id:
        return None
    try:
        return float(condition_id.split("_a")[-1])
    except ValueError:
        return None


def family_of(condition_id: str) -> str:
    """orig = historical five rates, att = the new 300 kSPS attenuations."""
    return "orig" if condition_id.startswith("orig_") else "att"


def main() -> None:
    args = parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    curve: dict[str, dict[str, dict[str, list]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    families: dict[str, str] = {}
    for entry in manifest["runs"]:
        tag = entry["tag"]
        family = entry.get("family", "main")
        families[tag] = family
        dump_path = Path(entry["samples"])
        data = load_dump(dump_path, entry.get("gop"))
        for condition_id, methods in data.items():
            attenuation = attenuation_of(condition_id)
            for method, arrays in methods.items():
                psnr, ssim = arrays["psnr"], arrays["ssim"]
                lower, upper = scene_cluster_ci(psnr, arrays["scene"])
                ssim_lower, ssim_upper = scene_cluster_ci(ssim, arrays["scene"])
                rows.append({
                    "tag": tag,
                    "family": family,
                    "gop": entry.get("gop"),
                    "condition_id": condition_id,
                    "condition_family": family_of(condition_id),
                    "attenuation_db": "" if attenuation is None else int(attenuation),
                    "method": method,
                    "frames": int(psnr.size),
                    "scenes": int(np.unique(arrays["scene"]).size),
                    "psnr_mean": float(psnr.mean()),
                    "psnr_ci95_lower": lower,
                    "psnr_ci95_upper": upper,
                    "ssim_mean": float(ssim.mean()),
                    "ssim_ci95_lower": ssim_lower,
                    "ssim_ci95_upper": ssim_upper,
                    "mse_mean": float(arrays["mse"].mean()),
                    "pooled_psnr": float(10.0 * np.log10(1.0 / max(arrays["mse"].mean(), 1e-12))),
                    "q25_rate": float(arrays["q25"].mean()),
                    "q30_rate": float(arrays["q30"].mean()),
                })
                if attenuation is not None:
                    curve[tag][method][int(attenuation)].append({
                        "psnr": float(psnr.mean()), "lower": lower, "upper": upper,
                        "q25": float(arrays["q25"].mean()), "q30": float(arrays["q30"].mean()),
                        "ssim": float(ssim.mean()),
                    })

    with open(out_dir / "metrics" / "per_condition.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"per_condition.csv: {len(rows)} rows")

    # family-level aggregate (needed for the ten-condition U1 model, where the
    # overall mean mixes two very different difficulty families)
    family_rows: list[dict] = []
    for entry in manifest["runs"]:
        data = load_dump(Path(entry["samples"]), entry.get("gop"))
        for method_name in {method for methods in data.values() for method in methods}:
            for family_name in ("att", "orig"):
                selection = [methods[method_name] for cid, methods in data.items()
                             if family_of(cid) == family_name and method_name in methods]
                if not selection:
                    continue
                condition_means = [float(item["psnr"].mean()) for item in selection]
                all_psnr = np.concatenate([item["psnr"] for item in selection])
                all_ssim = np.concatenate([item["ssim"] for item in selection])
                all_q25 = np.concatenate([item["q25"] for item in selection])
                family_rows.append({
                    "tag": entry["tag"],
                    "gop": entry.get("gop"),
                    "family": family_name,
                    "method": method_name,
                    "conditions": len(selection),
                    "frames": int(all_psnr.size),
                    "psnr_condition_equal": float(np.mean(condition_means)),
                    "psnr_frame_equal": float(all_psnr.mean()),
                    "ssim_mean": float(all_ssim.mean()),
                    "q25_rate": float(all_q25.mean()),
                })
    if family_rows:
        with open(out_dir / "metrics" / "family_summary.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(family_rows[0]))
            writer.writeheader()
            writer.writerows(family_rows)
        print(f"family_summary.csv: {len(family_rows)} rows")

    # per-scene table (same dumps, scene granularity) for the scene-level analysis
    scene_rows: list[dict] = []
    for entry in manifest["runs"]:
        data = load_dump(Path(entry["samples"]), entry.get("gop"))
        for condition_id, methods in data.items():
            attenuation = attenuation_of(condition_id)
            for method, arrays in methods.items():
                for scene in np.unique(arrays["scene"]):
                    mask = arrays["scene"] == scene
                    scene_rows.append({
                        "tag": entry["tag"],
                        "gop": entry.get("gop"),
                        "condition_id": condition_id,
                        "attenuation_db": "" if attenuation is None else int(attenuation),
                        "method": method,
                        "scene": f"{int(scene):03d}",
                        "frames": int(mask.sum()),
                        "psnr_mean": float(arrays["psnr"][mask].mean()),
                        "ssim_mean": float(arrays["ssim"][mask].mean()),
                        "mse_mean": float(arrays["mse"][mask].mean()),
                        "q25_rate": float(arrays["q25"][mask].mean()),
                    })
    if scene_rows:
        with open(out_dir / "metrics" / "per_scene.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(scene_rows[0]))
            writer.writeheader()
            writer.writerows(scene_rows)
        print(f"per_scene.csv: {len(scene_rows)} rows")

    # paired comparisons: recompute the scene-cluster delta from the same dumps
    paired_rows: list[dict] = []
    for pair in manifest.get("paired", []):
        dump_path = Path(pair["samples"])
        data = load_dump(dump_path, pair.get("gop"))
        deltas = []
        for condition_id, methods in data.items():
            if pair["method_a"] not in methods or pair["method_b"] not in methods:
                continue
            a, b = methods[pair["method_a"]], methods[pair["method_b"]]
            n = min(a["psnr"].size, b["psnr"].size)
            lower, upper = scene_cluster_delta(a["psnr"][:n], b["psnr"][:n], a["scene"][:n])
            delta = float((a["psnr"][:n] - b["psnr"][:n]).mean())
            deltas.append(delta)
            paired_rows.append({
                "tag": pair["tag"], "gop": pair.get("gop"), "condition_id": condition_id,
                "method_a": pair["method_a"], "method_b": pair["method_b"],
                "d_psnr": delta, "d_psnr_ci95_lower": lower, "d_psnr_ci95_upper": upper,
                "win_psnr": float((a["psnr"][:n] > b["psnr"][:n]).mean()),
            })
        if deltas:
            paired_rows.append({
                "tag": pair["tag"], "gop": pair.get("gop"), "condition_id": "CONDITION_EQUAL",
                "method_a": pair["method_a"], "method_b": pair["method_b"],
                "d_psnr": float(np.mean(deltas)),
                "d_psnr_ci95_lower": "", "d_psnr_ci95_upper": "",
                "win_psnr": "",
            })
    if paired_rows:
        with open(out_dir / "metrics" / "paired_ci.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired_rows[0]))
            writer.writeheader()
            writer.writerows(paired_rows)
        print(f"paired_ci.csv: {len(paired_rows)} rows")

    # full-video system rows
    full_rows: list[dict] = []
    for path in manifest.get("systems", []):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for condition_id, entry in payload["conditions"].items():
            for system, values in entry["systems"].items():
                full_rows.append({
                    "gop": payload["gop"], "condition_id": condition_id,
                    "attenuation_db": "" if entry["attenuation_db"] is None else entry["attenuation_db"],
                    "system": system, "n_total": values["n_total"],
                    "n_reference": values["n_reference"],
                    "mean_mse": values["mean_mse"], "mean_ssim": values["mean_ssim"],
                    "pooled_psnr": "" if values["pooled_psnr"] is None else values["pooled_psnr"],
                    "q25_rate": values["q25_rate"], "q30_rate": values["q30_rate"],
                    "payload_kib": values["payload_kib"],
                })
    if full_rows:
        with open(out_dir / "metrics" / "full_video.csv", "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(full_rows[0]))
            writer.writeheader()
            writer.writerows(full_rows)
        print(f"full_video.csv: {len(full_rows)} rows")

    # ------------------------------------------------------------------ figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"raw": "#586779", "sfp": "#087E83", "praf": "#7052A0", "praf_r0": "#B66B18"}
    markers = {"raw": "s", "sfp": "^", "praf": "o", "praf_r0": "D"}
    captions: list[str] = []

    def save(figure, name: str) -> None:
        figure.tight_layout()
        for extension in ("pdf", "png"):
            figure.savefig(out_dir / "figures" / f"{name}.{extension}",
                           dpi=300 if extension == "png" else None,
                           bbox_inches="tight", pad_inches=0.05)
        plt.close(figure)

    primary_tag = manifest["runs"][0]["tag"] if manifest.get("runs") else ""
    main_curves = {tag: methods for tag, methods in curve.items()
                   if families.get(tag, "main") == "main"}
    density_curves = {tag: methods for tag, methods in curve.items()
                      if families.get(tag) == "density"}

    # F-AT1: PSNR vs attenuation (main run only; density is F-AT3).
    # The measured A values are 0/60/70/80/90, so a single linear axis squeezes the
    # interesting 60-90 range into a third of the width; the figure therefore uses a
    # broken x axis (0 | 55-95), keeping the numeric spacing inside each segment.
    figure, (left, right) = plt.subplots(1, 2, figsize=(5.2, 2.7), sharey=True,
                                        gridspec_kw={"width_ratios": [1, 3.2], "wspace": 0.06})
    for tag, methods in main_curves.items():
        for method, values in methods.items():
            xs = sorted(values)
            ys = [np.mean([item["psnr"] for item in values[x]]) for x in xs]
            lo = [np.mean([item["lower"] for item in values[x]]) for x in xs]
            hi = [np.mean([item["upper"] for item in values[x]]) for x in xs]
            label = method if len(main_curves) == 1 else f"{method} ({tag})"
            style = dict(color=colors.get(method, None), marker=markers.get(method, "o"),
                         capsize=2, lw=1.2, ms=3.5, ls="-" if primary_tag == tag else "--",
                         alpha=1.0 if primary_tag == tag else 0.75, label=label)
            for axis, keep in ((left, lambda x: x <= 5), (right, lambda x: x >= 55)):
                keep_x = [x for x in xs if keep(x)]
                if not keep_x:
                    continue
                indices = [xs.index(x) for x in keep_x]
                axis.errorbar(keep_x, [ys[i] for i in indices],
                              yerr=[[ys[i] - lo[i] for i in indices],
                                    [hi[i] - ys[i] for i in indices]], **style)
    left.set_xlim(-6, 6)
    right.set_xlim(55, 95)
    left.set_xticks([0])
    right.set_xticks([60, 70, 80, 90])
    left.set_xlabel("")
    right.set_xlabel("attenuation A (dB)")
    left.set_ylabel("PSNR (dB)")
    left.spines["right"].set_visible(False)
    right.spines["left"].set_visible(False)
    right.tick_params(left=False)
    left.set_title("A=0", fontsize=7)
    left.grid(alpha=0.25, lw=0.5)
    right.grid(alpha=0.25, lw=0.5)
    # axis break marks
    for axis, sign in ((left, 1), (right, -1)):
        kwargs = dict(transform=axis.transAxes, color="k", clip_on=False, lw=0.8)
        offset = 0.015 * sign
        axis.plot((1 + offset, 1 - offset), (-0.02, 0.02), **kwargs)
        axis.plot((1 + offset, 1 - offset), (0.98, 1.02), **kwargs)
    right.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(figure, "F-AT1_psnr_vs_attenuation")
    captions.append(
        "F-AT1 | Restored PSNR vs the positive attenuation label A (0/60/70/80/90 dB, all at "
        "300 kSPS), L=10, 2,430 non-reference frames per condition. Solid = A1 (retrained on the "
        "new attenuations), dashed = R0 (historical weights, own priors). The x axis is broken "
        "between 0 and 55 dB so the measured 60-90 dB range stays readable; inside each segment "
        "the spacing is the true A spacing. Error bars: 27-scene cluster-bootstrap 95% CIs."
    )

    # F-AT2: joint gate pass rates
    figure, axes = plt.subplots(1, 2, figsize=(7.4, 2.7), sharey=True)
    for axis, gate, threshold in zip(axes, ("q25", "q30"), ((25, 0.90), (30, 0.95))):
        for tag, methods in main_curves.items():
            for method, values in methods.items():
                xs = sorted(values)
                ys = [np.mean([item[gate] for item in values[x]]) * 100.0 for x in xs]
                label = method if len(main_curves) == 1 else f"{method} ({tag})"
                axis.plot(xs, ys, color=colors.get(method, None),
                          marker=markers.get(method, "o"), lw=1.2, ms=3.5,
                          ls="-" if primary_tag == tag else "--",
                          alpha=1.0 if primary_tag == tag else 0.75, label=label)
        axis.set_xlabel("attenuation A (dB)")
        axis.set_ylabel(f"{gate.upper()} pass rate (%)")
        axis.grid(alpha=0.25, lw=0.5)
        axis.set_title(f"{gate.upper()} = PSNR≥{threshold[0]} dB and SSIM≥{threshold[1]:.2f}",
                       fontsize=7)
    axes[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(figure, "F-AT2_joint_gates")
    captions.append(
        "F-AT2 | Joint acceptance gates vs A (L=10). Q25 = PSNR≥25 dB and SSIM≥0.90, Q30 = "
        "PSNR≥30 dB and SSIM≥0.95, evaluated per frame; the gates are joint, not pure-PSNR "
        "thresholds."
    )

    # F-AT3: density (L) matrix, fixed weights
    density_gops = manifest.get("density") or [
        entry["gop"] for entry in manifest["runs"] if entry.get("family") == "density"
    ]
    if density_gops:
        figure, axes = plt.subplots(1, len(density_gops), figsize=(3.6 * len(density_gops), 2.7),
                                    sharey=True)
        axes = np.atleast_1d(axes)
        for axis, gop in zip(axes, density_gops):
            entry = next(item for item in manifest["runs"] if item.get("gop") == gop)
            for method, values in curve[entry["tag"]].items():
                xs = sorted(values)
                ys = [np.mean([item["psnr"] for item in values[x]]) for x in xs]
                lower = [np.mean([item["lower"] for item in values[x]]) for x in xs]
                upper = [np.mean([item["upper"] for item in values[x]]) for x in xs]
                axis.errorbar(xs, ys, yerr=[np.subtract(ys, lower), np.subtract(upper, ys)],
                              color=colors.get(method, None), marker=markers.get(method, "o"),
                              capsize=2, lw=1.2, ms=3.0, label=method)
            axis.set_title(f"L={gop} ({100 // gop}% digital references)", fontsize=7)
            axis.set_xlabel("attenuation A (dB)")
            axis.grid(alpha=0.25, lw=0.5)
        axes[0].set_ylabel("PSNR (dB)")
        axes[-1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        save(figure, "F-AT3_density")
        captions.append(
            "F-AT3 | Fixed-weight reference-density sweep: the L=10-trained model evaluated at "
            "L in {" + ", ".join(str(gop) for gop in density_gops) + "} "
            "(20/10/5% digital reference slots). No model is retrained per density; only the Key "
            "density changes. Error bars: 27-scene 95% CI."
        )

    # F-AT4: full-video system comparison
    if full_rows:
        systems = ["pure_analog", "analog_sfp", "hybrid", "ideal_digital"]
        style = {"pure_analog": ("#586779", "s", "--"), "analog_sfp": ("#087E83", "^", "--"),
                 "hybrid": ("#7052A0", "o", "-"), "ideal_digital": ("#2E8B57", "*", ":")}
        figure, axis = plt.subplots(figsize=(4.2, 2.7))
        # L-independent systems: one line each
        for system in ("pure_analog", "analog_sfp"):
            values = {int(row["attenuation_db"]): row for row in full_rows
                      if row["system"] == system and row["attenuation_db"] != ""}
            if not values:
                continue
            xs = sorted(values)
            axis.plot(xs, [values[x]["mean_ssim"] for x in xs], color=style[system][0],
                      marker=style[system][1], ls=style[system][2], lw=1.2, ms=3.5,
                      label=system)
        # Hybrid and Ideal Digital depend on L
        for gop in sorted({int(row["gop"]) for row in full_rows}):
            values = {int(row["attenuation_db"]): row for row in full_rows
                      if row["system"] == "hybrid" and int(row["gop"]) == gop
                      and row["attenuation_db"] != ""}
            if values:
                xs = sorted(values)
                axis.plot(xs, [values[x]["mean_ssim"] for x in xs], color=style["hybrid"][0],
                          marker=style["hybrid"][1], ls=style["hybrid"][2], lw=1.1, ms=3.0,
                          alpha=0.85, label=f"hybrid L={gop}")
            ideal = {int(row["attenuation_db"]): row for row in full_rows
                     if row["system"] == "ideal_digital" and int(row["gop"]) == gop
                     and row["attenuation_db"] != ""}
            if ideal and gop == min(int(row["gop"]) for row in full_rows):
                xs = sorted(ideal)
                axis.plot(xs, [ideal[x]["mean_ssim"] for x in xs],
                          color=style["ideal_digital"][0], marker=style["ideal_digital"][1],
                          ls=style["ideal_digital"][2], lw=1.1, ms=4.5, label="ideal digital (GT)")
        axis.set_xlabel("attenuation A (dB)")
        axis.set_ylabel("full-video SSIM")
        axis.set_ylim(0.0, 1.02)
        axis.grid(alpha=0.25, lw=0.5)
        axis.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        save(figure, "F-AT4_full_video")
        captions.append(
            "F-AT4 | Full-video SSIM of the systems vs A (2,700 frames per condition). Hybrid = "
            "GT at the L digital reference slots + PRAF elsewhere, so its quality depends on L; "
            "Pure Analog and Analog+SFP are 0%-digital systems; Ideal Digital is exact (GT)."
        )

    extra_captions = out_dir / "figures" / "F-AT5_captions.json"
    if extra_captions.exists():
        try:
            for key, value in json.loads(extra_captions.read_text(encoding="utf-8")).items():
                captions.append(f"{key} | {value}")
        except Exception:  # noqa: BLE001
            pass
    (out_dir / "figures" / "captions.md").write_text(
        "# Figure captions (draft)\n\n" + "\n\n".join(captions) + "\n", encoding="utf-8"
    )
    print(f"figures: {sorted(path.name for path in (out_dir / 'figures').glob('*.png'))}")


if __name__ == "__main__":
    main()

