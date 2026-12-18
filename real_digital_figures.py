r"""Figures + qualitative panels for the 2026-12-18 real-digital-reference round.

Figures (PDF+PNG) under runs/real_digital_reference_20261218/figures/:
  F-RD1_full_video_six_arms      full-video pooled PSNR/SSIM of the six arms, L=10, 3 Mbps 90 dB ref
  F-RD2_reference_ratio          pooled PSNR vs L (5/10/20) for hybrid measured / ideal / SFP / pure digital
  F-RD3_reference_bitrate        L=10: hybrid measured vs reference rate 1/2/3/4 Mbps (90 dB) + measured digital
  F-RD4_quality_vs_attenuation   measured receive quality vs attenuation (digital 85/90; analog 0..90 raw)
  F-RD5_qualitative_{case}       preset cases: median, low-gain, sync-abnormal (GT/Raw/SFP/Measured/Hybrid-Meas/Hybrid-Ideal + zoom)
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from real_digital_spec import ANALOG_CONDITION, ANALOG_STEM, CONDITIONS, DATA, RUN, SCENES

FIG = RUN / "figures"
MET = RUN / "metrics"
MAIN_REF = "digital_3Mbps_90dB"
ARMS = ["pure_analog", "analog_sfp", "pure_digital_measured", "hybrid_measured", "hybrid_ideal", "ideal_digital"]
LABELS = {"pure_analog": "Pure Analog (Raw)", "analog_sfp": "Analog+SFP",
          "pure_digital_measured": "Pure Digital (measured)", "hybrid_measured": "Hybrid (measured ref)",
          "hybrid_ideal": "Hybrid (ideal ref)", "ideal_digital": "Ideal Digital (GT)"}
COLORS = {"pure_analog": "0.45", "analog_sfp": "tab:orange", "pure_digital_measured": "tab:red",
          "hybrid_measured": "tab:blue", "hybrid_ideal": "tab:green", "ideal_digital": "0.1"}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fv_row(rows, ref, L, arm):
    return next(r for r in rows if r["ref_condition"] == ref and int(r["L"]) == L and r["arm"] == arm)


def figure1(rows) -> None:
    arms = [a for a in ARMS if a != "ideal_digital"]
    y = [float(fv_row(rows, MAIN_REF, 10, arm)["pooled_psnr"]) for arm in arms]
    s = [float(fv_row(rows, MAIN_REF, 10, arm)["ssim_mean_allframes"]) for arm in arms]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    axes[0].bar(range(len(arms)), y, color=[COLORS[a] for a in arms])
    axes[0].set_xticks(range(len(arms)), [LABELS[a].replace(" (", "\n(") for a in arms], fontsize=7, rotation=15)
    axes[0].set_ylabel("full-video pooled PSNR (dB)")
    axes[0].set_title("pooled PSNR (2700 frames); Ideal Digital = ∞")
    for i, value in enumerate(y):
        axes[0].annotate(f"{value:.2f}", (i, value), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    axes[1].bar(range(len(arms)), s, color=[COLORS[a] for a in arms])
    axes[1].set_xticks(range(len(arms)), [LABELS[a].replace(" (", "\n(") for a in arms], fontsize=7, rotation=15)
    axes[1].set_ylabel("full-video SSIM mean")
    axes[1].set_title("SSIM (11px Gaussian σ1.5; GT slots = 1.0)")
    for i, value in enumerate(s):
        axes[1].annotate(f"{value:.3f}", (i, value), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    fig.suptitle("Six arms, analog 300 kSPS A=90 dB + measured 3 Mbps/90 dB digital reference, L=10", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-RD1_full_video_six_arms.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure2(rows) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    for arm, marker in (("hybrid_measured", "o"), ("hybrid_ideal", "s"),
                        ("analog_sfp", "^"), ("pure_digital_measured", "v")):
        ys = [float(fv_row(rows, MAIN_REF, L, arm)["pooled_psnr"]) for L in (5, 10, 20)]
        ss = [float(fv_row(rows, MAIN_REF, L, arm)["ssim_mean_allframes"]) for L in (5, 10, 20)]
        axes[0].plot([5, 10, 20], ys, marker=marker, color=COLORS[arm], label=LABELS[arm])
        axes[1].plot([5, 10, 20], ss, marker=marker, color=COLORS[arm], label=LABELS[arm])
    axes[0].set_xlabel("L (Key spacing, frames)"); axes[0].set_ylabel("full-video pooled PSNR (dB)")
    axes[1].set_xlabel("L (Key spacing, frames)"); axes[1].set_ylabel("full-video SSIM mean")
    for axis in axes:
        axis.set_xticks([5, 10, 20]); axis.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Reference density: measured 3 Mbps/90 dB references vs ideal GT (same U1 weights)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-RD2_reference_ratio.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure3(rows) -> None:
    refs = ["digital_1Mbps_90dB", "digital_2Mbps_90dB", "digital_3Mbps_90dB", "digital_4Mbps_90dB"]
    rates = [1, 2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    hyb = [float(fv_row(rows, r, 10, "hybrid_measured")["pooled_psnr"]) for r in refs]
    dig = [float(fv_row(rows, r, 10, "pure_digital_measured")["pooled_psnr"]) for r in refs]
    ideal = float(fv_row(rows, MAIN_REF, 10, "hybrid_ideal")["pooled_psnr"])
    sfp = float(fv_row(rows, MAIN_REF, 10, "analog_sfp")["pooled_psnr"])
    axes[0].plot(rates, hyb, marker="o", color="tab:blue", label="Hybrid (measured ref)")
    axes[0].plot(rates, dig, marker="s", color="tab:red", label="Pure Digital (measured)")
    axes[0].axhline(ideal, color="tab:green", linestyle="--", label="Hybrid (ideal GT ref)")
    axes[0].axhline(sfp, color="tab:orange", linestyle=":", label="Analog+SFP")
    axes[0].set_xlabel("measured digital reference rate (Mbps, A=90 dB)")
    axes[0].set_ylabel("full-video pooled PSNR (dB)")
    axes[0].set_xticks(rates); axes[0].grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7)
    hyb_s = [float(fv_row(rows, r, 10, "hybrid_measured")["ssim_mean_allframes"]) for r in refs]
    dig_s = [float(fv_row(rows, r, 10, "pure_digital_measured")["ssim_mean_allframes"]) for r in refs]
    ideal_s = float(fv_row(rows, MAIN_REF, 10, "hybrid_ideal")["ssim_mean_allframes"])
    sfp_s = float(fv_row(rows, MAIN_REF, 10, "analog_sfp")["ssim_mean_allframes"])
    axes[1].plot(rates, hyb_s, marker="o", color="tab:blue")
    axes[1].plot(rates, dig_s, marker="s", color="tab:red")
    axes[1].axhline(ideal_s, color="tab:green", linestyle="--")
    axes[1].axhline(sfp_s, color="tab:orange", linestyle=":")
    axes[1].set_xlabel("measured digital reference rate (Mbps, A=90 dB)")
    axes[1].set_ylabel("full-video SSIM mean"); axes[1].set_xticks(rates); axes[1].grid(alpha=0.3)
    fig.suptitle("Reference bitrate sensitivity at L=10 (analog 300 kSPS A=90 dB; 27 test scenes x 100 frames)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-RD3_reference_bitrate.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def figure4() -> None:
    # measured digital quality per condition (our unified 11px-Gaussian SSIM, test 27 scenes)
    with gzip.open(MET / "digital_reference_per_frame.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    agg = {}
    for r in rows:
        agg.setdefault(r["ref_condition"], []).append((float(r["psnr"]), float(r["ssim"])))
    cond = {c[0]: (c[1], c[2]) for c in CONDITIONS}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    for rate in (1, 2, 3, 4):
        xs, ys_p, ys_s = [], [], []
        for name, (r_, a_) in cond.items():
            if r_ != rate:
                continue
            values = agg[name]
            xs.append(a_); ys_p.append(np.mean([v[0] for v in values])); ys_s.append(np.mean([v[1] for v in values]))
        order = np.argsort(xs)
        axes[0].plot(np.array(xs)[order], np.array(ys_p)[order], marker="o", label=f"{rate} Mbps digital")
        axes[1].plot(np.array(xs)[order], np.array(ys_s)[order], marker="o", label=f"{rate} Mbps digital")
    # analog 300 kSPS raw from the earlier round (same metric implementation, test 27 scenes)
    att = json.loads(Path("runs/attenuation_300ksps_20261213/metrics/a1_test_l10.json").read_text(encoding="utf-8"))
    axs, aps, ass = [], [], []
    for cid in ("att_r300_a000", "att_r300_a060", "att_r300_a070", "att_r300_a080", "att_r300_a090"):
        e = att["conditions"][cid]["methods"]["raw"]
        axs.append(int(cid[-3:])); aps.append(e["psnr"]["mean"]); ass.append(e["ssim"]["mean"])
    order = np.argsort(axs)
    axes[0].plot(np.array(axs)[order], np.array(aps)[order], marker="x", color="0.2", linestyle="--",
                 label="analog 300 kSPS (raw)")
    axes[1].plot(np.array(axs)[order], np.array(ass)[order], marker="x", color="0.2", linestyle="--",
                 label="analog 300 kSPS (raw)")
    axes[0].set_xlabel("positive attenuation label A (dB)"); axes[0].set_ylabel("per-frame PSNR mean (dB)")
    axes[1].set_xlabel("positive attenuation label A (dB)"); axes[1].set_ylabel("SSIM mean (11px Gaussian)")
    axes[0].legend(frameon=False, fontsize=7); axes[0].grid(alpha=0.3); axes[1].grid(alpha=0.3)
    fig.suptitle("Measured receive quality vs attenuation: real digital BMP vs analog RAW (27 test scenes)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F-RD4_quality_vs_attenuation.{ext}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def load_sync_flags() -> dict[tuple[str, int], bool]:
    flags = {}
    with gzip.open(RUN / "source_manifest.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] == MAIN_REF and int(row["scene"]) in SCENES:
                flags[(row["scene"], int(row["frame"]))] = (int(row["predicted_rows_n"]) > 0
                                                           or int(row["row_sync_ok_false_n"]) > 0)
    return flags


def qualitative() -> None:
    import torch

    from analog_models import build_analog_model
    from multi_channel_data import MultiChannelDataset, multi_channel_collate

    with gzip.open(RUN / "per_frame.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["ref_condition"] == MAIN_REF and r["L"] == "10"]
    by_key = {}
    for r in rows:
        by_key.setdefault((r["scene"], int(r["frame"])), {})[r["arm"]] = r
    nonref = [(k, v) for k, v in by_key.items() if int(v["hybrid_measured"]["is_reference"]) == 0]
    sync = load_sync_flags()
    # case rules (preset, recorded):
    med = sorted(nonref, key=lambda kv: float(kv[1]["hybrid_measured"]["psnr"]))[len(nonref) // 2]
    low = min(nonref, key=lambda kv: float(kv[1]["hybrid_measured"]["psnr"]) - float(kv[1]["analog_sfp"]["psnr"]))
    def adjacent_sync(kv):
        scene, frame = kv[0]
        prev = (frame // 10) * 10
        nxt = min(((frame // 10) + 1) * 10, 90)
        return sync.get((scene, prev), False) or sync.get((scene, nxt), False)
    sync_candidates = [kv for kv in nonref if adjacent_sync(kv)]
    sync_case = sorted(sync_candidates, key=lambda kv: float(kv[1]["hybrid_measured"]["psnr"]))[len(sync_candidates) // 2]
    cases = {"median": med, "low_gain": low, "sync_abnormal": sync_case}
    print("cases:", {k: (v[0], round(float(v[1]["hybrid_measured"]["psnr"]), 2)) for k, v in cases.items()}, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    def load_model(path, kind, base):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        if kind == "nafnet":
            model = build_analog_model(kind, base=base).to(device)
        else:
            model = build_analog_model(kind, base=base, num_neighbors=6, num_keys=2).to(device)
        model.load_state_dict(ckpt["model"]); model.eval(); return model
    sfp = load_model("runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt", "nafnet", 32)
    praf = load_model("runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt", "burstk", 64)
    ds_m = MultiChannelDataset(split="test", conditions=[ANALOG_CONDITION], gop=10, crop_size=0, train=False,
                               cache_root=str(DATA / "base/cache"), restored_root=str(DATA / "base/restored"),
                               warped_root=str(DATA / "warped_measured" / MAIN_REF),
                               neighbor_offsets=(-3, -2, -1, 1, 2, 3), prealigned=True, preload=False,
                               sfp_meta_gop=10, scene_list=SCENES)
    ds_i = MultiChannelDataset(split="test", conditions=[ANALOG_CONDITION], gop=10, crop_size=0, train=False,
                               cache_root=str(DATA / "base/cache"), restored_root=str(DATA / "base/restored"),
                               warped_root=str(DATA / "warped_ideal"),
                               neighbor_offsets=(-3, -2, -1, 1, 2, 3), prealigned=True, preload=False,
                               sfp_meta_gop=10, scene_list=SCENES)
    digital_all = np.load(DATA / "digital" / f"{MAIN_REF}.npy", mmap_mode="r")
    manifest = {}
    for case, (key, arm_rows) in cases.items():
        scene_name, frame = key
        local = int(scene_name) - 243
        im = next(i for i, (s, _, f) in enumerate(ds_m.records) if s == int(scene_name) and f == frame)
        ii = next(i for i, (s, _, f) in enumerate(ds_i.records) if s == int(scene_name) and f == frame)
        bm = multi_channel_collate([ds_m[im]]); bi = multi_channel_collate([ds_i[ii]])
        with torch.no_grad():
            noisy = bm["noisy"].float().div_(255.0).to(device)
            clean = bm["clean"].float().div_(255.0).to(device)
            meta = bm["meta"].to(device); sfp_meta = bm["sfp_meta"].to(device)
            prior = bm["prior"].float().div_(255.0).to(device)
            nm = bm["neighbors"].float().div_(255.0).to(device); km = bm["keys"].float().div_(255.0).to(device)
            ni = bi["neighbors"].float().div_(255.0).to(device); ki = bi["keys"].float().div_(255.0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                sfp_out = sfp(noisy, meta=sfp_meta)["restored"].float().clamp(0, 1)
                pm = praf(noisy, nm, km, meta, prior=prior)["restored"].float().clamp(0, 1)
                pi = praf(noisy, ni, ki, meta, prior=prior)["restored"].float().clamp(0, 1)
        from losses import ssim_per_sample

        def metrics(pred, target):
            mse = (pred - target).pow(2).mean().clamp_min(1e-10)
            psnr = float(10 * torch.log10(1.0 / mse))
            ssim = float(ssim_per_sample(pred, target))
            return psnr, ssim

        gt = clean
        meas_dig = torch.from_numpy(np.array(digital_all[local, frame])).float().div_(255.0).to(device)[None, None]
        images = {"GT": gt, "Raw": noisy, "SFP": sfp_out, "Measured digital": meas_dig,
                  "Hybrid (measured ref)": pm, "Hybrid (ideal ref)": pi}
        names = list(images)
        scores = {k: ((float("inf"), 1.0) if k == "GT" else metrics(v, gt)) for k, v in images.items()}
        err = (meas_dig[0] - gt[0]).abs()[0].detach().cpu().numpy()
        win = 64
        integral = np.pad(np.cumsum(np.cumsum(err, 0), 1), ((1, 0), (1, 0)))
        total = integral[win:, win:] - integral[:-win, win:] - integral[win:, :-win] + integral[:-win, :-win]
        y0, x0 = np.unravel_index(np.argmax(total), total.shape)
        roi = (int(x0), int(y0), win, win)
        fig, axes = plt.subplots(2, len(names), figsize=(13.2, 4.6))
        for col, name in enumerate(names):
            img = images[name][0, 0].detach().cpu().numpy()
            axes[0][col].imshow(img, cmap="gray", vmin=0, vmax=1)
            title_score = ("lossless (PSNR inf, SSIM 1)" if name == "GT"
                           else f"PSNR {scores[name][0]:.2f} dB / SSIM {scores[name][1]:.3f}")
            axes[0][col].set_title(f"{name}\n{title_score}", fontsize=6.5)
            axes[0][col].add_patch(plt.Rectangle((roi[0], roi[1]), roi[2], roi[3], fill=False, edgecolor="tab:orange", linewidth=1))
            axes[1][col].imshow(img[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]], cmap="gray", vmin=0, vmax=1)
            axes[1][col].set_title("zoom ROI 64x64", fontsize=6)
            for r in (0, 1):
                axes[r][col].set_xticks([]); axes[r][col].set_yticks([])
        fig.suptitle(f"{case}: scene {scene_name}, frame {frame}, L=10, measured ref {MAIN_REF} (bit_rate 3 Mbps, A=90 dB)")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"F-RD5_qualitative_{case}.{ext}", dpi=170, bbox_inches="tight")
        plt.close(fig)
        manifest[case] = {"scene": scene_name, "frame": frame, "L": 10, "ref_condition": MAIN_REF,
                          "ref_rate_mbps": 3.0, "ref_attenuation_db": 90, "roi": {"x": roi[0], "y": roi[1], "w": win, "h": win},
                          "selection": {"median": "median hybrid_measured PSNR among non-reference frames",
                                        "low_gain": "minimum (hybrid_measured - analog_sfp) PSNR among non-reference frames",
                                        "sync_abnormal": "median hybrid_measured PSNR among non-reference targets whose adjacent legal refs contain a row-sync-abnormal frame"}[case],
                          "adjacent_ref_sync_abnormal": bool(adjacent_sync((key, arm_rows))),
                          "psnr": {k: ("inf" if v[0] == float("inf") else v[0]) for k, v in scores.items()}, "ssim": {k: v[1] for k, v in scores.items()}}
        print(case, manifest[case]["psnr"], flush=True)
    (FIG / "F-RD5_qualitative_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = read_csv(RUN / "full_video.csv")
    figure1(rows); figure2(rows); figure3(rows); figure4()
    qualitative()
    print("figures done")


if __name__ == "__main__":
    main()
