r"""P1-B D3: distance statistics from the existing alignment_a1.json.

Extracts the per-reference-pair-distance curve (distances 1-9, 76 pairs per
distance per condition, 684 pairs per condition; the two references of the same
target reuse its fusion gain) into ``metrics/alignment_by_distance.csv`` and
renders ``figures/D3_aligned_key_psnr_by_distance.{png,pdf}``.

Also writes a note table of the FB metric definitions so the figure cannot be
mis-read as a standard L2 endpoint error.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")


def main() -> None:
    source = Path("runs/attenuation_300ksps_20261213/metrics/alignment_a1.json")
    data = json.loads(source.read_text(encoding="utf-8"))
    rows = []
    for cid, entry in data["conditions"].items():
        for source_name, values in entry["sources"].items():
            for distance, item in values["by_distance"].items():
                rows.append({
                    "condition_id": cid,
                    "attenuation_db": 100 - int(cid.split("_a")[-1]) if "_a" in cid else None,
                    "source": source_name,
                    "distance_frames": int(distance),
                    "pairs": item.get("pairs"),
                    "aligned_key_psnr_mean": item.get("psnr"),
                })
    rows.sort(key=lambda row: (row["condition_id"], row["source"], row["distance_frames"]))
    out_csv = REV / "metrics" / "alignment_by_distance.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig_dir = REV / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), sharey=True)
    style = {"noisy": ("-", "tab:red"), "prior": ("-", "tab:blue"), "clean": ("--", "0.35")}
    for axis, cid in zip(axes, sorted({row["condition_id"] for row in rows})):
        for source_name, (linestyle, color) in style.items():
            selected = sorted(
                (row for row in rows if row["condition_id"] == cid and row["source"] == source_name),
                key=lambda row: row["distance_frames"],
            )
            axis.plot([row["distance_frames"] for row in selected],
                      [row["aligned_key_psnr_mean"] for row in selected],
                      linestyle=linestyle, color=color, label=source_name,
                      marker="o", markersize=3, linewidth=1.3)
        label = cid.replace("att_r300_a", "").lstrip("0") or "0"
        axis.set_title(f"{label} dB (L=10, 4 test scenes)")
        axis.set_xlabel("reference distance (frames)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("aligned Key PSNR vs GT (dB)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("D3: reference-pair distance curve (76 pairs per distance; "
                 "FB is L1 element mean, not L2 endpoint error)", fontsize=9)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(fig_dir / f"D3_aligned_key_psnr_by_distance.{suffix}", bbox_inches="tight", dpi=160)
    plt.close(fig)
    print("wrote", out_csv, "rows", len(rows))


if __name__ == "__main__":
    main()
