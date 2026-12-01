#!/usr/bin/env python
"""Align cascaded test outputs to the canonical direction-specific clean-v2 splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def main() -> None:
    args = parse_args()
    source_rows = list(read_jsonl(args.source_manifest))
    split_rows = list(read_jsonl(args.split_manifest))
    source_by_id = unique_rows_by_id(source_rows, label="source manifest")
    split_ids = [sample_id(row) for row in split_rows]
    if len(split_ids) != len(set(split_ids)):
        raise SystemExit("error: clean-v2 split contains duplicate sample IDs")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"error: output already exists: {args.output}")
    if args.report.exists() and not args.overwrite:
        raise SystemExit(f"error: report already exists: {args.report}")

    output_rows: list[dict[str, Any]] = []
    missing_ids: list[str] = []
    failed_ids: list[str] = []
    successful_ids: list[str] = []
    for ordinal, (sample, reference) in enumerate(zip(split_ids, split_rows)):
        source = source_by_id.get(sample)
        if source is None:
            missing_ids.append(sample)
            output_rows.append(missing_row(ordinal, sample, reference, args.stage, args.model))
            continue
        row = json.loads(json.dumps(source))
        row["source_row_index"] = source.get("row_index")
        row["row_index"] = ordinal
        row["input"] = enriched_input(row.get("input"), reference, sample)
        absolutize_output(row, args.source_manifest.parent)
        if row.get("status", "success") == "success":
            successful_ids.append(sample)
        else:
            failed_ids.append(sample)
        output_rows.append(row)

    report = {
        "schema_version": 1,
        "source_manifest": str(args.source_manifest),
        "split_manifest": str(args.split_manifest),
        "output_manifest": str(args.output),
        "stage": args.stage,
        "model": args.model,
        "source_row_count": len(source_rows),
        "split_row_count": len(split_rows),
        "output_row_count": len(output_rows),
        "successful_count": len(successful_ids),
        "failed_source_count": len(failed_ids),
        "missing_source_count": len(missing_ids),
        "failed_source_sample_ids": failed_ids,
        "missing_source_sample_ids": missing_ids,
        "extra_source_count": len(set(source_by_id) - set(split_ids)),
        "sample_order_matches_split": [row["sample_id"] for row in output_rows] == split_ids,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, output_rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"manifest={args.output}")
    print(f"report={args.report}")
    print(json.dumps({key: report[key] for key in (
        "output_row_count", "successful_count", "failed_source_count",
        "missing_source_count", "extra_source_count", "sample_order_matches_split"
    )}, sort_keys=True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=["t2s", "t2a"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def sample_id(row: dict[str, Any]) -> str:
    value = row.get("sample_id")
    if isinstance(value, str) and value:
        return value
    audio_file = row.get("audio_file")
    if isinstance(audio_file, str) and audio_file:
        return Path(audio_file).stem
    raise ValueError("row has no sample ID or audio_file")


def unique_rows_by_id(rows: list[dict[str, Any]], *, label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample = sample_id(row)
        if sample in result:
            raise ValueError(f"{label} contains duplicate sample ID: {sample}")
        result[sample] = row
    return result


def enriched_input(value: Any, reference: dict[str, Any], sample: str) -> dict[str, Any]:
    result = dict(value) if isinstance(value, dict) else {}
    result["source_sample_id"] = sample
    for key, item in reference.items():
        result[key] = item
    return result


def absolutize_output(row: dict[str, Any], source_dir: Path) -> None:
    output = row.get("output")
    if not isinstance(output, dict):
        return
    for key in ("audio_file", "speech_file", "file"):
        value = output.get(key)
        if isinstance(value, str) and value and not Path(value).is_absolute():
            output[key] = str((source_dir / value).resolve())


def missing_row(
    ordinal: int,
    sample: str,
    reference: dict[str, Any],
    stage: str,
    model: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "row_index": ordinal,
        "source_row_index": None,
        "sample_id": sample,
        "stage": stage,
        "model": model,
        "status": "error",
        "input": enriched_input(None, reference, sample),
        "output": None,
        "timing": {"inference_seconds": None},
        "error": {
            "type": "MissingSourceRowError",
            "message": "sample is in the canonical clean-v2 test split but absent from the cascaded source manifest",
        },
    }


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
