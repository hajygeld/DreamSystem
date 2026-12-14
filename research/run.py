"""Dream System research bundle. Check the frozen results and the separate-morning replay."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify(root):
    manifest = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    seen = set()
    for line in manifest:
        digest, name = line.split("  ", 1)
        path = (root / name).resolve()
        if not path.is_relative_to(root) or name in seen:
            raise ValueError("Invalid package manifest")
        seen.add(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Package file differs: {name}. Extract a clean copy.")
    if not {"README.md", "run.py", "release/reproduce.py", "morning/data/bank.npz"} <= seen:
        raise ValueError("Incomplete package manifest")
    print(f"Verified {len(seen)} package files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sampled",
        action="store_true",
        help="also rerun the 199 shuffles and 199 shifts of the morning study",
    )
    parser.add_argument(
        "--exact",
        action="store_true",
        help="rebuild all exact morning assignment histograms (several minutes)",
    )
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="rescore recording conditions and check aggregate results from other studies",
    )
    parser.add_argument(
        "--events", action="store_true", help="also run the home detail and synthetic event checks"
    )
    parser.add_argument(
        "--lode", type=Path, help="optional LODE directory containing Records.csv and Data.zip"
    )
    parser.add_argument("--weights", type=Path, help="directory with the five official checkpoints")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    if bool(args.lode) != bool(args.weights):
        parser.error("Pass --lode and --weights together.")
    for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[env] = "1"
    sys.dont_write_bytecode = True
    verify(ROOT)
    sys.path.insert(0, str(ROOT / "release"))
    from morning import replay

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "release/reproduce.py"),
                "--controls",
                "0",
                "--out",
                str(Path(tmp) / "observed.json"),
            ],
            cwd=ROOT,
            check=True,
        )
    print("\nSeparate morning replay")
    raw = (args.lode, args.weights, args.device) if args.lode else None
    replay.run(sampled=args.sampled, exact=args.exact, raw=raw)
    if args.events:
        from reconstruction import events

        events.run()
    if args.experiments:
        from experiments import checks

        checks.run()
    print("\nAll requested checks passed.")


if __name__ == "__main__":
    main()
