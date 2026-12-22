"""Download Linux (python 3.11, x86_64) wheels for the Docker image on the host.

Use this when network access from inside Docker is slow or unreliable: the
Dockerfile installs from ``docker/wheels/`` offline whenever it contains wheels.

Usage:
    python scripts/prefetch_docker_wheels.py            # CPU torch
    python scripts/prefetch_docker_wheels.py --cuda     # CUDA 12.6 torch (much larger)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEELS = ROOT / "docker" / "wheels"
PLATFORM_ARGS = [
    "--python-version", "3.11", "--implementation", "cp", "--abi", "cp311", "--only-binary=:all:",
    *[arg for tag in ("manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64", "linux_x86_64")
      for arg in ("--platform", tag)],
]


def pip_download(*args: str) -> None:
    cmd = [sys.executable, "-m", "pip", "download", "-d", str(WHEELS), *PLATFORM_ARGS, *args]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    WHEELS.mkdir(parents=True, exist_ok=True)
    flavour = "cu126" if args.cuda else "cpu"
    pip_download(f"torch==2.6.0+{flavour}", f"torchvision==0.21.0+{flavour}",
                 "--index-url", f"https://download.pytorch.org/whl/{flavour}",
                 "--extra-index-url", "https://pypi.org/simple")
    # Everything else from PyPI; torch lines are excluded so the CPU/CUDA choice above is kept.
    requirements = [line for line in (ROOT / "requirements.txt").read_text().splitlines()
                    if line.strip() and not line.startswith("#") and not line.startswith(("torch", "torchvision"))]
    # Linux-only dependencies that pip skips when evaluating markers on a Windows/macOS host.
    linux_only = ["hf-xet>=1.1.3,<2.0.0"]
    pip_download(*requirements, *linux_only)
    print(f"Wheels in {WHEELS}: {len(list(WHEELS.glob('*.whl')))}")


if __name__ == "__main__":
    main()
