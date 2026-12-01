#!/usr/bin/env python
"""Build matched/mismatched inputs for the v8 strong-negative experiment.

The provenance names the intended v8 judge protocol; this builder runs no judge.
The fixed v6 review exporter is a separate historical workflow and does not
consume this provenance as evidence that v6 and v8 judgments are interchangeable.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from project_paths import root_path
from scripts.build_dataset_pair_eval_manifest import _manifest_row


DEFAULT_MAPPING = Path(
    "data/manifests/geval_audio_strong_negatives/clean_v2_test_v1/mismatch_pairs.jsonl"
)
DEFAULT_DATASET_CONFIG = Path("configs/ttas_dataset.json")
DEFAULT_A2S_FILTERED = Path("data/manifests/clean_v2/a2s/ttas_test.jsonl")
DEFAULT_S2A_FILTERED = Path("data/manifests/clean_v2/s2a/ttas_test.jsonl")


def main() -> None:
    args = _parser().parse_args()
    output_root = args.output_root or (
        root_path("results_root")
        / "evals/target_manifests/dataset_pair/ttas/test/geval_audio_strong_negatives"
        / args.run_id
    )
    outputs = {
        "a2s": output_root / "t2s_a2s_mismatch.jsonl",
        "s2a": output_root / "t2a_s2a_mismatch.jsonl",
        "a2s_matched": output_root / "t2s_a2s_matched.jsonl",
        "s2a_matched": output_root / "t2a_s2a_matched.jsonl",
        "provenance": output_root / "provenance.json",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"error: output exists: {existing[0]} (pass --overwrite to replace it)")

    dataset_config = _read_json(args.dataset_config)
    dataset_root = Path(dataset_config["dataset_root"])
    mapping = list(_iter_jsonl(args.mapping))
    a2s_by_id = _rows_by_id(args.a2s_filtered_manifest)
    s2a_by_id = _rows_by_id(args.s2a_filtered_manifest)
    manifests = build_manifests(
        mapping=mapping,
        a2s_by_id=a2s_by_id,
        s2a_by_id=s2a_by_id,
        dataset_root=dataset_root,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(outputs["a2s"], manifests["a2s"])
    _write_jsonl(outputs["s2a"], manifests["s2a"])
    _write_jsonl(outputs["a2s_matched"], manifests["a2s_matched"])
    _write_jsonl(outputs["s2a_matched"], manifests["s2a_matched"])
    provenance = {
        "schema_version": 1,
        "run_id": args.run_id,
        "dataset": "ttas",
        "dataset_version": "geval_audio_v6_clean_v2",
        "split": "test",
        "pairing": "confirmed_class_disjoint_strong_negative",
        "metric": "geval_audio_plausibility",
        "prompt_version": "geval_audio_plausibility_v8_independent_anchor_coverage",
        "mismatch_mapping": str(args.mapping),
        "a2s_filtered_manifest": str(args.a2s_filtered_manifest),
        "s2a_filtered_manifest": str(args.s2a_filtered_manifest),
        "row_count_per_direction": len(mapping),
        "manifests": {key: str(path) for key, path in outputs.items() if key != "provenance"},
    }
    outputs["provenance"].write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for key, path in outputs.items():
        print(f"{key}={path}")
    print(f"rows_per_direction={len(mapping)}")


def build_manifests(
    *,
    mapping: list[dict[str, Any]],
    a2s_by_id: dict[str, dict[str, Any]],
    s2a_by_id: dict[str, dict[str, Any]],
    dataset_root: Path,
) -> dict[str, list[dict[str, Any]]]:
    if not mapping:
        raise ValueError("Mismatch mapping is empty")
    original_ids: set[str] = set()
    donor_ids: set[str] = set()
    result: dict[str, list[dict[str, Any]]] = {
        "a2s": [],
        "s2a": [],
        "a2s_matched": [],
        "s2a_matched": [],
    }
    for index, pair in enumerate(mapping):
        original_audio_id = _required_text(pair, "original_audio_id")
        original_speech_id = _required_text(pair, "original_speech_id")
        mismatched_audio_id = _required_text(pair, "mismatched_audio_id")
        mismatched_speech_id = _required_text(pair, "mismatched_speech_id")
        if original_audio_id != original_speech_id:
            raise ValueError(f"Original IDs differ in mapping row {index}")
        if mismatched_audio_id != mismatched_speech_id:
            raise ValueError(f"Mismatched IDs differ in mapping row {index}")
        if original_audio_id == mismatched_audio_id:
            raise ValueError(f"Mapping row {index} is not mismatched")
        if original_audio_id in original_ids:
            raise ValueError(f"Duplicate original ID: {original_audio_id}")
        if mismatched_audio_id in donor_ids:
            raise ValueError(f"Duplicate mismatched donor ID: {mismatched_audio_id}")
        original_ids.add(original_audio_id)
        donor_ids.add(mismatched_audio_id)

        try:
            anchor_a2s = a2s_by_id[original_audio_id]
            anchor_s2a = s2a_by_id[original_audio_id]
            donor_a2s = a2s_by_id[mismatched_audio_id]
            donor_s2a = s2a_by_id[mismatched_audio_id]
        except KeyError as exc:
            raise ValueError(f"Mapping ID is absent from a filtered direction: {exc.args[0]}") from exc

        _validate_mapping_text(pair, anchor_a2s, donor_a2s, index)
        a2s = _manifest_row(
            source=anchor_a2s,
            ordinal=index,
            dataset_root=dataset_root,
            stage="t2s",
            direction="a2s",
            skip_missing=False,
        )
        s2a = _manifest_row(
            source=anchor_s2a,
            ordinal=index,
            dataset_root=dataset_root,
            stage="t2a",
            direction="s2a",
            skip_missing=False,
        )
        assert a2s is not None and s2a is not None
        matched_a2s = copy.deepcopy(a2s)
        matched_s2a = copy.deepcopy(s2a)
        for row, direction in ((matched_a2s, "a2s"), (matched_s2a, "s2a")):
            row["pair_control_provenance"] = {
                "pairing": "original_matched_control",
                "direction": direction,
                "original_sample_id": original_audio_id,
            }
            row.setdefault("model_extra", {})["output_source"] = "matched_filtered_dataset_audio"
        result["a2s_matched"].append(matched_a2s)
        result["s2a_matched"].append(matched_s2a)

        a2s["output_file"] = str(_dataset_file(dataset_root, donor_a2s, "speech_file"))
        s2a["output_file"] = str(_dataset_file(dataset_root, donor_s2a, "audio_file"))
        for row, direction in ((a2s, "a2s"), (s2a, "s2a")):
            row["sample_id"] = original_audio_id
            row["mismatch_provenance"] = {
                "pairing": "confirmed_class_disjoint_strong_negative",
                "direction": direction,
                "original_sample_id": original_audio_id,
                "donor_sample_id": mismatched_audio_id,
            }
            row.setdefault("model_extra", {})["output_source"] = "mismatched_filtered_dataset_audio"
        result["a2s"].append(a2s)
        result["s2a"].append(s2a)

    if original_ids & donor_ids:
        raise ValueError("Original and mismatched donor ID sets overlap")
    return result


def _validate_mapping_text(
    pair: dict[str, Any],
    anchor: dict[str, Any],
    donor: dict[str, Any],
    index: int,
) -> None:
    expected = {
        "original_audio_caption": anchor.get("audio_cap"),
        "original_speech_transcript": anchor.get("speech_text"),
        "mismatched_audio_caption": donor.get("audio_cap"),
        "mismatched_speech_transcript": donor.get("speech_text"),
    }
    for field, value in expected.items():
        if pair.get(field) != value:
            raise ValueError(f"Mapping metadata differs from filtered manifest at row {index}: {field}")


def _rows_by_id(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in _iter_jsonl(path):
        sample_id = Path(_required_text(row, "audio_file")).stem
        if sample_id in result:
            raise ValueError(f"Duplicate sample ID in {path}: {sample_id}")
        result[sample_id] = row
    return result


def _dataset_file(dataset_root: Path, row: dict[str, Any], field: str) -> Path:
    path = Path(_required_text(row, field))
    resolved = path if path.is_absolute() else dataset_root / path
    if not resolved.is_file():
        raise ValueError(f"Missing dataset file: {resolved}")
    return resolved


def _required_text(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing required field {field!r}")
    return value


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--dataset-config", type=Path, default=DEFAULT_DATASET_CONFIG)
    parser.add_argument("--a2s-filtered-manifest", type=Path, default=DEFAULT_A2S_FILTERED)
    parser.add_argument("--s2a-filtered-manifest", type=Path, default=DEFAULT_S2A_FILTERED)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    main()
