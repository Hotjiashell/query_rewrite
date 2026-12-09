"""Summarize first-round cases selected in a saved two-round evaluation."""

import argparse
import json
from pathlib import Path


def summarize(artifact):
    records = artifact.get("records") if isinstance(artifact, dict) else None
    if not isinstance(records, list):
        raise ValueError("input must contain a records array")

    selected_case_count = 0
    for position, record in enumerate(records, start=1):
        numbers = record.get("selected_numbers") if isinstance(record, dict) else None
        if not isinstance(numbers, list):
            raise ValueError(f"record {position} must contain a selected_numbers array")
        selected_case_count += len(numbers)

    sample_count = len(records)
    return {
        "sample_count": sample_count,
        "selected_case_count": selected_case_count,
        "average_selected_cases": selected_case_count / sample_count if sample_count else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to round2_selection.json or final_results.json",
    )
    args = parser.parse_args(argv)
    try:
        artifact = json.loads(args.input.read_text(encoding="utf-8"))
        summary = summarize(artifact)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
