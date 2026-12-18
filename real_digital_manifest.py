r"""Write audit/asset_hashes.json: weights, base caches, digital arrays, warped caches hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from real_digital_spec import ANALOG_STEM, CONDITIONS, DATA, MAIN_DIGITAL, REF_DESIGNS, RUN, SCENES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    assets = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "weights": {}, "digital_arrays": {},
              "base": {}, "warped_ideal": {}, "warped_measured": {}, "key_caches": {}}
    for name, path in (
        ("u1_sfp_raw24k", "runs/attenuation_300ksps_20261213/u1_sfp_24k/best.pt"),
        ("u1_praf_ema52k", "runs/attenuation_300ksps_20261213/u1_praf_ssim/best_ema.pt"),
    ):
        assets["weights"][name] = {"path": path, "sha256": sha256_file(Path(path))}
    for name, rate, att in CONDITIONS:
        path = DATA / "digital" / f"{name}.npy"
        assets["digital_arrays"][name] = {"path": str(path), "sha256": sha256_file(path),
                                           "bit_rate_mbps": rate, "attenuation_db": att}
    for rel in ("base/cache/clean.npy", f"base/cache/noisy_{ANALOG_STEM}.npy",
                f"base/restored/restored_{ANALOG_STEM}.npy", "base/cache/summary.json",
                "base/restored/summary.json"):
        path = DATA / rel
        assets["base"][rel] = {"path": str(path), "sha256": sha256_file(path)}
    for name in ("summary.json", f"warped_neighbors_{ANALOG_STEM}_6ref.npy"):
        path = DATA / "warped_ideal" / name
        assets["warped_ideal"][name] = {"path": str(path), "sha256": sha256_file(path)}
    for gop in (5, 10, 20):
        key = f"warped_keys_{ANALOG_STEM}_gop{gop}.npy"
        assets["warped_ideal"][key] = {"sha256": sha256_file(DATA / "warped_ideal" / key)}
    for ref in REF_DESIGNS:
        assets["warped_measured"][ref] = {}
        for path in sorted((DATA / "warped_measured" / ref).glob("*")):
            if path.suffix in (".npy", ".json"):
                assets["warped_measured"][ref][path.name] = sha256_file(path)
        assets["key_caches"][ref] = sorted(
            (p.name, sha256_file(p)) for p in (DATA / "warped_measured" / ref).glob("warped_keys_*.npy"))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        commit = "unknown"
    assets["code_commit"] = commit
    assets["scene_list"] = SCENES
    (RUN / "audit").mkdir(parents=True, exist_ok=True)
    (RUN / "audit" / "asset_hashes.json").write_text(json.dumps(assets, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    print("wrote asset_hashes.json")


if __name__ == "__main__":
    main()
