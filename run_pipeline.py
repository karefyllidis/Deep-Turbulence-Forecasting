#!/usr/bin/env python3
"""Run download → extract → visualise in one go (2D only). Execute from repo root.

Download and extract are cached (see their scripts' docstrings), so reruns with an
unchanged configs/jhtdb.yaml are cheap and need no JHTDB_TOKEN.
"""
import subprocess
from pathlib import Path

r = Path(__file__).resolve().parent
subprocess.run(["python3", str(r / "scripts/download_jhtdb_data.py")], check=True, cwd=r)
subprocess.run(["python3", str(r / "scripts/extract_data_2D.py")], check=True, cwd=r)
subprocess.run(["python3", str(r / "scripts/visualise_2d.py"), "--animate"], check=True, cwd=r)

    