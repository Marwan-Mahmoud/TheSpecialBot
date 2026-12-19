#!/usr/bin/env python
"""Download original football datasets used for data preparation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thespecialbot.config import get_settings
from thespecialbot.data.download import download_all_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download datasets even when all expected files already exist.",
    )
    args = parser.parse_args()
    settings = get_settings()
    download_all_datasets(settings.datasets_dir, force=args.force)


if __name__ == "__main__":
    main()
