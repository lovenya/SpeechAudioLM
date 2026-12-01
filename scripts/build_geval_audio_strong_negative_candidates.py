#!/usr/bin/env python
"""Build a minimal, confirmed strong-negative mapping from filtered TTAS pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DEFAULT_CONFIG = Path("configs/geval_audio_strong_negatives_clean_v2.json")
DEFAULT_OUTPUT_ROOT = Path("data/manifests/geval_audio_strong_negatives/clean_v2_test_v1")

STOPWORDS = {
    "about", "after", "again", "almost", "also", "and", "any", "are", "around", "before",
    "being", "but", "can", "could", "did", "does", "doing", "down", "for", "from", "get",
    "got", "had", "has", "have", "here", "how", "into", "just", "let", "like", "make",
    "makes", "making", "more", "much", "near", "need", "noise", "not", "now", "off", "one",
    "only", "our", "out", "over", "really", "said", "say", "see", "she", "should", "some",
    "someone", "something", "sound", "sounds", "still", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "thing", "this", "those", "through", "too", "under", "very",
    "was", "were", "what", "when", "where", "while", "why", "will", "with", "would", "you", "your",
    "background", "loud", "quiet", "noise", "noisy", "hear", "heard", "listen", "look", "watch",
}


def main() -> None:
    args = _build_parser().parse_args()
    config = _read_json(args.config)
    output_root = args.output_root
    outputs = {
        "jsonl": output_root / "mismatch_pairs.jsonl",
        "csv": output_root / "mismatch_pairs.csv",
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"error: output exists: {existing[0]} (pass --overwrite to replace the confirmed mapping)")

    candidates = build_candidates(config)
    output_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl(outputs["jsonl"], candidates)
    _write_csv(outputs["csv"], candidates)
    print(f"mismatch_jsonl={outputs['jsonl']}")
    print(f"mapping_csv={outputs['csv']}")
    print(f"confirmed_mismatch_pairs={len(candidates)}")


def build_candidates(config: dict[str, Any]) -> list[dict[str, Any]]:
    inputs = config["inputs"]
    a2s_rows = list(_iter_jsonl(Path(inputs["a2s_filtered_manifest"])))
    s2a_rows = list(_iter_jsonl(Path(inputs["s2a_filtered_manifest"])))
    class_rows = list(_iter_jsonl(Path(inputs["audio_class_manifest"])))
    a2s_ids = {_sample_id(row) for row in a2s_rows}
    s2a_ids = {_sample_id(row) for row in s2a_rows}
    shared_ids = a2s_ids & s2a_ids
    family_by_class = _family_lookup(config["scene_families"])
    allowed_family_pairs = {frozenset(pair) for pair in config["candidate_family_pairs"]}

    eligible: list[dict[str, Any]] = []
    for row in class_rows:
        reason = _eligibility_failure(row, shared_ids, family_by_class, config["eligibility"])
        if reason:
            continue
        prepared = dict(row)
        prepared["scene_family"] = family_by_class[row["primary_audio_class"]]
        prepared["grounding_terms"] = sorted(_tokens(row["audio_cap"]) & _tokens(row["speech_text"]))
        prepared["speech_word_count"] = len(re.findall(r"[A-Za-z]+", row["speech_text"]))
        eligible.append(prepared)

    rng = random.Random(int(config["seed"]))
    ordered_anchors = _balanced_anchor_order(eligible, rng)
    target = int(config["confirmed_mismatch_pair_count"])
    matching = config["matching"]
    used_donors: set[str] = set()
    selected_anchor_ids: set[str] = set()
    candidate_rows: list[dict[str, Any]] = []

    for anchor in ordered_anchors:
        if len(candidate_rows) >= target:
            break
        anchor_id = anchor["sample_id"]
        if anchor_id in used_donors:
            continue
        donor_options = [
            donor
            for donor in eligible
            if _valid_cross_pair(
                anchor,
                donor,
                allowed_family_pairs=allowed_family_pairs,
                matching=matching,
                used_donors=used_donors,
                selected_anchor_ids=selected_anchor_ids,
            )
        ]
        if not donor_options:
            continue
        donor_options.sort(key=lambda donor: _donor_rank(anchor, donor, config["seed"]))
        donor = donor_options[0]
        used_donors.add(donor["sample_id"])
        selected_anchor_ids.add(anchor_id)
        candidate_rows.append(_candidate_record(anchor, donor))

    if len(candidate_rows) < target:
        raise ValueError(f"Could build only {len(candidate_rows)} of {target} confirmed mismatch pairs")

    return candidate_rows


def _eligibility_failure(
    row: dict[str, Any],
    shared_ids: set[str],
    family_by_class: dict[str, str],
    eligibility: dict[str, Any],
) -> str | None:
    sample_id = _sample_id(row)
    if eligibility.get("require_membership_in_both_filtered_directions") and sample_id not in shared_ids:
        return "not_in_both_filtered_directions"
    class_name = row.get("primary_audio_class")
    if class_name in set(eligibility.get("excluded_primary_audio_classes", [])):
        return "excluded_primary_audio_class"
    if class_name not in family_by_class:
        return "class_has_no_scene_family"
    debug = row.get("audio_class_assignment_debug") or {}
    if eligibility.get("require_nonweak_audio_class") and debug.get("weak_priority_assignment"):
        return "weak_audio_class_assignment"
    if eligibility.get("require_primary_class_to_equal_strongest_class"):
        if class_name != debug.get("strongest_class_by_score"):
            return "primary_class_not_strongest_by_score"
    grounding = _tokens(str(row.get("audio_cap") or "")) & _tokens(str(row.get("speech_text") or ""))
    if eligibility.get("require_caption_speech_grounding_term") and not grounding:
        return "no_explicit_caption_speech_grounding_term"
    return None


def _valid_cross_pair(
    anchor: dict[str, Any],
    donor: dict[str, Any],
    *,
    allowed_family_pairs: set[frozenset[str]],
    matching: dict[str, Any],
    used_donors: set[str],
    selected_anchor_ids: set[str],
) -> bool:
    if donor["sample_id"] == anchor["sample_id"] or donor["sample_id"] in used_donors:
        return False
    if matching.get("keep_anchor_and_donor_sets_disjoint") and donor["sample_id"] in selected_anchor_ids:
        return False
    if matching.get("require_different_primary_audio_class"):
        if donor["primary_audio_class"] == anchor["primary_audio_class"]:
            return False
    if frozenset((anchor["scene_family"], donor["scene_family"])) not in allowed_family_pairs:
        return False
    if matching.get("require_zero_retained_audio_tag_overlap"):
        if set(anchor.get("retained_audio_tags") or []) & set(donor.get("retained_audio_tags") or []):
            return False
    if matching.get("require_zero_cross_grounding_term_overlap"):
        if _tokens(anchor["audio_cap"]) & _tokens(donor["speech_text"]):
            return False
        if _tokens(anchor["speech_text"]) & _tokens(donor["audio_cap"]):
            return False
    max_words = int(matching["maximum_speech_word_count_difference"])
    if abs(anchor["speech_word_count"] - donor["speech_word_count"]) > max_words:
        return False
    if matching.get("require_same_speaker_gender") and anchor.get("speaker_gender") != donor.get("speaker_gender"):
        return False
    return True


def _donor_rank(anchor: dict[str, Any], donor: dict[str, Any], seed: int) -> tuple[Any, ...]:
    gender_mismatch = anchor.get("speaker_gender") != donor.get("speaker_gender")
    emotion_mismatch = anchor.get("speaker_emotion") != donor.get("speaker_emotion")
    word_delta = abs(anchor["speech_word_count"] - donor["speech_word_count"])
    tie = hashlib.sha256(f"{seed}:{anchor['sample_id']}:{donor['sample_id']}".encode()).hexdigest()
    return gender_mismatch, emotion_mismatch, word_delta, tie


def _balanced_anchor_order(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["primary_audio_class"]].append(row)
    for values in grouped.values():
        rng.shuffle(values)
    ordered: list[dict[str, Any]] = []
    class_names = sorted(grouped)
    while any(grouped.values()):
        for class_name in class_names:
            if grouped[class_name]:
                ordered.append(grouped[class_name].pop())
    return ordered


def _candidate_record(anchor: dict[str, Any], donor: dict[str, Any]) -> dict[str, str]:
    return {
        "original_audio_id": Path(anchor["audio_file"]).stem,
        "original_speech_id": Path(anchor["speech_file"]).stem,
        "mismatched_audio_id": Path(donor["audio_file"]).stem,
        "mismatched_speech_id": Path(donor["speech_file"]).stem,
        "original_audio_caption": anchor["audio_cap"],
        "original_speech_transcript": anchor["speech_text"],
        "mismatched_audio_caption": donor["audio_cap"],
        "mismatched_speech_transcript": donor["speech_text"],
    }


def _tokens(text: str) -> set[str]:
    normalized = {_normalize_token(token) for token in re.findall(r"[A-Za-z]+", text.lower())}
    return {token for token in normalized if _usable_token(token)}


def _usable_token(token: str) -> bool:
    return len(token) >= 3 and token not in STOPWORDS


def _normalize_token(token: str) -> str:
    irregular = {"noises": "noise", "buses": "bus"}
    if token in irregular:
        return irregular[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _family_lookup(families: dict[str, list[str]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for family, classes in families.items():
        for class_name in classes:
            if class_name in result:
                raise ValueError(f"Class {class_name!r} belongs to multiple scene families")
            result[class_name] = family
    return result


def _sample_id(row: dict[str, Any]) -> str:
    value = row.get("sample_id")
    return str(value) if value else Path(str(row["audio_file"])).stem


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    return parser


if __name__ == "__main__":
    main()
