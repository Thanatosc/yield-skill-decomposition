"""Build the complete county-year feature table from a completed Daymet task."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.phase2_panel import build_weather_feature_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "phase2" / "county_year_weather_features.csv",
    )
    args = parser.parse_args()
    manifest = build_weather_feature_table(
        PROJECT_ROOT,
        daymet_run_dir=PROJECT_ROOT / "results" / "phase2" / "tasks" / args.run_id,
        output_csv=args.output,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
