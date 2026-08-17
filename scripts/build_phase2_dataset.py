"""Build the frozen observed-target Phase 2 analysis panel and manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.phase2_dataset import persist_phase2_panel

OUTPUT = PROJECT_ROOT / "data" / "processed" / "phase2" / "phase2_observed_panel.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest = persist_phase2_panel(PROJECT_ROOT, output_csv=args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
