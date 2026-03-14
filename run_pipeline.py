#!/usr/bin/env python3
"""Run download → extract → visualise in one go. Execute from repo root."""
import subprocess
from pathlib import Path

r = Path(__file__).resolve().parent
#subprocess.run(["python3", str(r / "scripts/download_jhtdb_cutout.py")], check=True, cwd=r)
subprocess.run(["python3", str(r / "scripts/extract_isotropic_2d_slices.py")], check=True, cwd=r)
subprocess.run(["python3", str(r / "scripts/visualise_2d_slices.py"), "--animate"], check=True, cwd=r)
