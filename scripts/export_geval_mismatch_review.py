#!/usr/bin/env python3
"""Export the fixed 120-pair v6 mismatch review as a portable site.

This exporter requires saved v6 judgments and their original selection. The v8
manifest-building workflow is separate; its provenance does not satisfy these
version checks. Bundle outputs, raw judgments, and media remain outside Git.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from project_paths import dataset_path, root_path

VERSION = "geval_audio_plausibility_v6"
POLICY = "geval_weighted_mean_v1_no_caps"
CRITERIA = {
    "a2s": ["scenario_plausibility", "controlled_detail", "expressive_delivery_fit", "target_modality_success", "perceptual_audio_quality"],
    "s2a": ["scenario_plausibility", "controlled_detail", "contextual_acoustic_fit", "target_modality_success", "perceptual_audio_quality"],
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def selected_rows(path, ids):
    result = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            sid = row["sample_id"]
            if sid not in ids:
                continue
            if sid in result:
                raise ValueError(f"Duplicate selected ID {sid} in {path}")
            result[sid] = row
    if set(result) != ids:
        raise ValueError(f"Missing selected IDs in {path}: {sorted(ids - set(result))}")
    return result


def validate_judgment(row, direction, input_rel, output_rel):
    if (row.get("split"), row.get("status"), row.get("prompt_version"), row.get("scoring_policy_version")) != ("test", "complete", VERSION, POLICY):
        raise ValueError(f"Incompatible evaluation: {row.get('sample_id')}")
    expected_direction = "audio_to_speech" if direction == "a2s" else "speech_to_audio"
    if row.get("direction") != expected_direction:
        raise ValueError("Wrong evaluation direction")
    for field, relative in [("source_audio_file", input_rel), ("generated_audio_file", output_rel)]:
        # Old cluster prefixes differ; require the exact modality directory and filename.
        if Path(row[field]).parts[-2:] != Path(relative).parts:
            raise ValueError(f"Wrong audio assigned to {field}: {row[field]} != {relative}")
    if set(row["criteria"]) != set(CRITERIA[direction]):
        raise ValueError("Missing or unexpected criteria")
    numerator = denominator = 0.0
    for name, judgment in row["criteria"].items():
        score = judgment.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 1 <= score <= 5:
            raise ValueError(f"Invalid {name} score")
        if not judgment.get("feedback", "").strip() or not judgment.get("raw_response", "").strip():
            raise ValueError(f"Missing feedback or response for {name}")
        if not judgment.get("runtime_prompt", {}).get("backend_formatted_prompt"):
            raise ValueError(f"Missing exact judge prompt for {name}")
        weight = row["criterion_weights"][name]
        if weight != 1.0:
            raise ValueError("Unexpected v6 criterion weight")
        numerator += score * weight
        denominator += weight
    if not math.isclose(numerator / denominator, row["final_score"], abs_tol=1e-9):
        raise ValueError("Total score disagrees with criteria")


def export(output, run_id, make_zip=False):
    output = output.resolve()
    archive = output.with_suffix(".zip")
    if output.exists() or (make_zip and archive.exists()):
        raise FileExistsError(f"Refusing to overwrite existing bundle/archive: {output}")
    mapping_path = REPO / "data/manifests/geval_audio_strong_negatives/clean_v2_test_v1/mismatch_pairs.jsonl"
    pairs = [json.loads(line) for line in mapping_path.read_text(encoding="utf-8").splitlines()]
    ids = {p["original_audio_id"] for p in pairs}
    if len(pairs) != 120 or len(ids) != 120:
        raise ValueError("Expected exactly 120 unique confirmed pairs")
    for pair in pairs:
        for key in ["original_audio_id", "original_speech_id", "mismatched_audio_id", "mismatched_speech_id"]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", pair[key]):
                raise ValueError(f"Unsafe sample ID: {pair[key]}")
        if pair["original_audio_id"] != pair["original_speech_id"] or pair["mismatched_audio_id"] != pair["mismatched_speech_id"]:
            raise ValueError("Audio/speech IDs disagree in confirmed mapping")
        if pair["original_audio_id"] == pair["mismatched_audio_id"]:
            raise ValueError("Self mismatch")
    all_ids = ids | {p["mismatched_audio_id"] for p in pairs}
    policy_path = REPO / "configs/ttas_geval_audio_v6_clean_v2.json"
    clean_policy = read_json(policy_path)
    ledger_path = REPO / "data/quality/ttas_geval_audio_v6_eligibility_v2.jsonl"
    ledger = selected_rows(ledger_path, all_ids)
    for direction in CRITERIA:
        manifest = REPO / f"data/manifests/clean_v2/{direction}/ttas_test.jsonl"
        members = {Path(json.loads(line)["audio_file"]).stem for line in manifest.read_text().splitlines()}
        if not all_ids <= members:
            raise ValueError(f"Selected samples missing from filtered {direction} test split")
        if any(row["split"] != "test" or not row[direction]["keep"] for row in ledger.values()):
            raise ValueError("Selected sample fails filtered eligibility")

    result_root = root_path("results_root")
    matched_root = result_root / clean_policy["source_result"]["merged_root_relative_to_results"]
    source_files = {"mapping": mapping_path, "clean_policy": policy_path, "eligibility": ledger_path}
    evaluations = {}
    for direction, stage in [("a2s", "t2s"), ("s2a", "t2a")]:
        source_files[f"{direction}_matched"] = matched_root / f"dataset_test_{direction}/backend_output.jsonl"
        source_files[f"{direction}_mismatched"] = result_root / f"evals/stages/{direction}/{stage}/dataset_pair/ttas/test/{run_id}/geval_audio_plausibility/{run_id}/artifacts/dedicated-script/geval_audio_plausibility/output.jsonl"
        for variant in ["matched", "mismatched"]:
            evaluations[(direction, variant)] = selected_rows(source_files[f"{direction}_{variant}"], ids)

    cases, media_paths = [], set()
    for index, pair in enumerate(pairs):
        sid, donor = pair["original_audio_id"], pair["mismatched_audio_id"]
        for direction in CRITERIA:
            input_kind, output_kind = ("audio", "speech") if direction == "a2s" else ("speech", "audio")
            input_rel = f"{input_kind}/{sid}.wav"
            case = {"case_id": f"{direction}:{sid}", "pair_number": index + 1, "direction": direction, "ids_and_texts": pair,
                    "input": {"media": f"media/{input_rel}", "sample_id": sid, "kind": input_kind}, "criteria_order": CRITERIA[direction]}
            media_paths.add(input_rel)
            for variant, output_id in [("matched", sid), ("mismatched", donor)]:
                output_rel = f"{output_kind}/{output_id}.wav"
                row = evaluations[(direction, variant)][sid]
                validate_judgment(row, direction, input_rel, output_rel)
                if variant == "matched" and row["final_score"] != ledger[sid][direction]["final_score"]:
                    raise ValueError("Matched raw score disagrees with eligibility ledger")
                case[variant] = {"media": f"media/{output_rel}", "sample_id": output_id, "kind": output_kind,
                                 "final_score": row["final_score"], "criteria": copy.deepcopy(row["criteria"]),
                                 "criterion_weights": row["criterion_weights"], "status": row["status"]}
                media_paths.add(output_rel)
            cases.append(case)
    dataset_root = dataset_path("ttas")
    for relative in media_paths:
        path = dataset_root / relative
        if not path.is_file() or path.stat().st_size < 44:
            raise FileNotFoundError(f"Missing/empty audio: {path}")
    print(f"Validated {len(cases)} comparisons, {len(cases)*10} criterion judgments, {len(media_paths)} audio files", flush=True)

    output.mkdir(parents=True)
    (output / "raw").mkdir()
    media_index = []
    for relative in sorted(media_paths):
        src, dest = dataset_root / relative, output / "media" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        checksum = digest(src)
        if digest(dest) != checksum:
            raise RuntimeError(f"Audio checksum mismatch: {relative}")
        media_index.append({"path": f"media/{relative}", "bytes": dest.stat().st_size, "sha256": checksum})
    for (direction, variant), rows in evaluations.items():
        with (output / "raw" / f"{direction}_{variant}.jsonl").open("w", encoding="utf-8") as handle:
            for sid in [p["original_audio_id"] for p in pairs]:
                handle.write(json.dumps(rows[sid], ensure_ascii=False) + "\n")
    bundle = {"schema_version": 1, "bundle_id": f"geval-mismatch-{run_id}", "created_at": datetime.now(timezone.utc).isoformat(),
              "prompt_version": VERSION, "scoring_policy_version": POLICY, "pair_count": 120, "case_count": len(cases),
              "scale": [1, 5], "cases": cases}
    write_json(output / "review_data.json", bundle)
    # Classic script works when index.html is opened directly from Windows Explorer.
    (output / "review_data.js").write_text("window.REVIEW_DATA = " + json.dumps(bundle, ensure_ascii=True) + ";\n", encoding="utf-8")
    with (output / "criterion_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = ["case_id", "direction", "original_id", "mismatched_id", "criterion", "matched_score", "mismatched_score", "matched_feedback", "mismatched_feedback"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            for criterion in case["criteria_order"] + ["total"]:
                row = dict(case_id=case["case_id"], direction=case["direction"], original_id=case["input"]["sample_id"], mismatched_id=case["mismatched"]["sample_id"], criterion=criterion)
                for variant in ["matched", "mismatched"]:
                    row[f"{variant}_score"] = case[variant]["final_score"] if criterion == "total" else case[variant]["criteria"][criterion]["score"]
                    row[f"{variant}_feedback"] = "" if criterion == "total" else case[variant]["criteria"][criterion]["feedback"]
                writer.writerow(row)
    assets = REPO / "scripts/assets/geval_mismatch_review"
    for name in ["index.html", "style.css", "app.js", "README.txt"]:
        shutil.copyfile(assets / name, output / name)
    provenance = {"bundle_id": bundle["bundle_id"], "sources": {key: {"path": str(path), "sha256": digest(path)} for key, path in source_files.items()},
                  "media": media_index, "selection": "Exactly the 120 confirmed pairs; original and donor IDs in both clean-v2 test manifests.",
                  "note": "Matched evaluations predate mismatches. Clean-v2 was filtered using this metric; this is a selected-subset diagnostic, not independent validation."}
    write_json(output / "provenance.json", provenance)
    validation = {"ok": True, "pairs": 120, "comparisons": len(cases), "evaluations": len(cases)*2, "criterion_scores_and_feedback": len(cases)*10,
                  "media_count": len(media_index), "media_bytes": sum(m["bytes"] for m in media_index), "media_copy_sha256_verified": True,
                  "checks": ["unique ID joins", "filtered test membership", "input and output modality and IDs", "five finite scores and nonempty feedback/response/prompt per evaluation", "prompt and scoring versions", "totals reconstructed from weights", "matched totals agree with eligibility ledger"]}
    write_json(output / "validation.json", validation)
    if make_zip:
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as handle:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    handle.write(path, Path(output.name) / path.relative_to(output))
        with zipfile.ZipFile(archive) as handle:
            bad = handle.testzip()
            if bad:
                raise RuntimeError(f"ZIP integrity failure: {bad}")
        print(f"zip={archive} bytes={archive.stat().st_size} sha256={digest(archive)}", flush=True)
    print(json.dumps(validation, indent=2))
    print(f"bundle={output}")
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20260917_2138")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("Invalid run ID")
    export(args.output_dir or root_path("exports_root") / f"geval_mismatch_review_{args.run_id}", args.run_id, args.zip)
