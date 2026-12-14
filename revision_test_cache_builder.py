r"""P0-A3 unit tests for the warped cache builder (2 scenes, tiny flow scale).

Checks:
1. full L10 build -> keys-only L5/20 -> keys-only L10 again: neighbour and L10
   SHA must stay identical (the old whole-entry merge lost them);
2. incompatible teacher / flow source / offsets / scene list / missing array are
   refused with a non-zero exit;
3. the test-scene (scene_list) cache mode indexes arrays by scene-list position.

Output: ``revision_20261214/audit/builder_tests.txt`` + exit code.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REV = Path("runs/attenuation_300ksps_20261213/revision_20261214")
BASE = REV / "audit" / "tmp_builder_test"
SRC = Path("data/multi_channel_cache")
RESTORED = Path("data/multi_channel_restored")
COND = "att_r300_a000"
SCENES = [0, 1]
STEM = "att_r300_a000"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slice_copy(source: Path, target: Path) -> None:
    array = np.load(source, mmap_mode="r")
    out = np.lib.format.open_memmap(target, mode="w+", dtype=np.uint8,
                                    shape=(len(SCENES), 100, array.shape[2], array.shape[3]))
    for position, scene in enumerate(SCENES):
        out[position] = array[scene]
    out.flush()
    del out


def build(*extra: str) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, "build_multi_channel_warped_cache.py",
        "--cache-root", str(BASE / "cache"), "--analog-cache-root", str(BASE / "cache"),
        "--restored-root", str(BASE / "restored"), "--out", str(BASE / "warped"),
        "--conditions", COND, "--scene-list", ",".join(str(s) for s in SCENES),
        "--flow-scale", "0.25", "--workers", "2", *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def main() -> None:
    log_lines = []
    if BASE.exists():
        shutil.rmtree(BASE)
    for name in ("cache", "restored", "warped"):
        (BASE / name).mkdir(parents=True, exist_ok=True)
    slice_copy(SRC / "clean.npy", BASE / "cache" / "clean.npy")
    slice_copy(SRC / f"noisy_{STEM}.npy", BASE / "cache" / f"noisy_{STEM}.npy")
    slice_copy(RESTORED / f"restored_{STEM}.npy", BASE / "restored" / f"restored_{STEM}.npy")
    restored_summary = {
        "kind": "multi_channel_restored_cache", "teacher_only": True,
        "checkpoint_sha256": "a" * 64, "gop_for_metadata": 10,
        "scene_list": SCENES, "conditions": {COND: {"array": f"restored_{STEM}.npy"}},
        "complete": True,
    }
    (BASE / "restored" / "summary.json").write_text(json.dumps(restored_summary), encoding="utf-8")

    def record(step: str, result: subprocess.CompletedProcess, expect_ok: bool) -> bool:
        ok = (result.returncode == 0) == expect_ok
        log_lines.append(f"{step}: returncode={result.returncode} expected_ok={expect_ok} -> "
                         f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            log_lines.append((result.stdout + result.stderr)[-800:])
        return ok

    tests = []
    tests.append(record("full L10 build", build("--gops", "10"), True))
    summary = json.loads((BASE / "warped" / "summary.json").read_text(encoding="utf-8"))
    entry = summary["conditions"][COND]
    neighbour_sha = entry["neighbors"]["sha256"]
    l10_sha = entry["keys"]["10"]["sha256"]
    tests.append(record("keys-only L5,20", build("--keys-only", "--gops", "5,20"), True))
    summary = json.loads((BASE / "warped" / "summary.json").read_text(encoding="utf-8"))
    entry = summary["conditions"][COND]
    ok = (entry["neighbors"] is not None and entry["neighbors"]["sha256"] == neighbour_sha
          and entry["keys"]["10"]["sha256"] == l10_sha and set(entry["keys"]) == {"5", "10", "20"})
    tests.append(ok)
    log_lines.append(f"neighbours and L10 SHA preserved after keys-only: {'PASS' if ok else 'FAIL'}")
    tests.append(record("keys-only L10 again", build("--keys-only", "--gops", "10"), True))
    entry = json.loads((BASE / "warped" / "summary.json").read_text(encoding="utf-8"))["conditions"][COND]
    ok = entry["keys"]["10"]["sha256"] == l10_sha and entry["neighbors"]["sha256"] == neighbour_sha
    tests.append(ok)
    log_lines.append(f"L10 SHA unchanged on rebuild: {'PASS' if ok else 'FAIL'}")

    # incompatible teacher
    alt = json.loads((BASE / "restored" / "summary.json").read_text(encoding="utf-8"))
    alt["checkpoint_sha256"] = "b" * 64
    alt_dir = BASE / "restored_alt"
    alt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASE / "restored" / f"restored_{STEM}.npy", alt_dir / f"restored_{STEM}.npy")
    (alt_dir / "summary.json").write_text(json.dumps(alt), encoding="utf-8")
    alt_cmd = [
        sys.executable, "build_multi_channel_warped_cache.py",
        "--cache-root", str(BASE / "cache"), "--analog-cache-root", str(BASE / "cache"),
        "--restored-root", str(alt_dir), "--out", str(BASE / "warped"),
        "--conditions", COND, "--scene-list", ",".join(str(s) for s in SCENES),
        "--flow-scale", "0.25", "--workers", "2", "--keys-only", "--gops", "10",
    ]
    result = subprocess.run(alt_cmd, capture_output=True, text=True)
    tests.append(record("incompatible teacher", result, False))
    tests.append(record("flow diagnostic in normal out",
                        build("--flow-source", "clean", "--namespace", "gt_flow", "--keys-only",
                              "--gops", "10"), False))
    tests.append(record("different offsets",
                        build("--neighbors-only", "--offsets=-4,-2,-1,1,2,4"), False))
    tests.append(record("different scene list",
                        build("--keys-only", "--gops", "10", "--scene-list", "1,2"), False))
    (BASE / "warped" / f"warped_keys_{STEM}_gop5.npy").unlink()
    tests.append(record("missing array", build("--keys-only", "--gops", "10"), False))

    result = "PASS" if all(tests) else "FAIL"
    log_lines.append(f"RESULT: {result} ({sum(tests)}/{len(tests)})")
    out = REV / "audit" / "builder_tests.txt"
    out.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print("\n".join(log_lines))
    if BASE.exists():
        shutil.rmtree(BASE, ignore_errors=True)
    if result != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

