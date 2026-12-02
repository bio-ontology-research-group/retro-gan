#!/usr/bin/env python3
"""Run from a source checkout; large artifacts stay outside the code history."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retro_gan.data.pipeline import main

if __name__ == "__main__":
    main()
