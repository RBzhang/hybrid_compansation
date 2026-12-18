r"""Recompute the test-scene metrics of the source audit with the corrected formulas.

(The first audit pass had a precedence bug in the PSNR scaling and an unpackbits
axis bug in the bit-difference; the SSIM7 values were correct.  This script
recomputes PSNR/bitdiff for the seven conditions on the 27 test scenes and
updates audit/source_metrics_test.csv + audit/source_audit.json.)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from real_digital_audit import CONDITIONS, GT_ROOT, ROOT as RAW_ROOT, RUN, TEST_SCENES, UPSTREAM, load_img, ssim7_batch

AUDIT = RUN / "audit"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = list(csv.DictReader((AUDIT / "source_metrics_test.csv").open(encoding="utf-8")))
    audit = json.loads((AUDIT / "source_audit.json").read_text(encoding="utf-8"))
    for row in rows:
        cond_name = row["condition"]
        preds, gts = [], []
        for scene in TEST_SCENES:
            for frame in range(100):
                preds.append(load_img(RAW_ROOT / cond_name / scene / f"{frame:08d}.bmp"))
                gts.append(load_img(GT_ROOT / scene / f"{frame:08d}.png"))
        preds = np.stack(preds).astype(np.uint8)
        gts = np.stack(gts).astype(np.uint8)
        psnrs, bitdiffs = [], []
        for start in range(0, len(preds), 128):
            p = preds[start:start + 128].astype(np.float32)
            g = gts[start:start + 128].astype(np.float32)
            mse = ((p - g) ** 2).mean(axis=(1, 2))
            psnrs.extend((10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10))).tolist())
            xor = np.bitwise_xor(preds[start:start + 128], gts[start:start + 128])
            bitdiffs.extend((np.unpackbits(xor, axis=-1).mean(axis=1) * 100.0).tolist())
        psnr = np.array(psnrs)
        bitdiff = np.array(bitdiffs)
        row["psnr_mean"] = str(float(psnr.mean()))
        row["psnr_p50"] = str(float(np.median(psnr)))
        row["bitdiff_pct_mean"] = str(float(bitdiff.mean()))
        audit["conditions"][cond_name]["test_scene_metrics"] = row
        print(cond_name, "psnr %.2f" % psnr.mean(), "bitdiff %.4f%%" % bitdiff.mean(),
              "upstream", UPSTREAM[cond_name][0], UPSTREAM[cond_name][2], flush=True)
    with (AUDIT / "source_metrics_test.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (AUDIT / "source_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
