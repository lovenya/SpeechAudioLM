import copy
import json
import tempfile
import unittest
from pathlib import Path

from scripts.export_geval_mismatch_review import CRITERIA, POLICY, VERSION, selected_rows, validate_judgment


class ReviewIntegrityTests(unittest.TestCase):
    def row(self, direction="a2s"):
        source, target = ("audio", "speech") if direction == "a2s" else ("speech", "audio")
        return {
            "sample_id": "original", "split": "test", "status": "complete",
            "prompt_version": VERSION, "scoring_policy_version": POLICY,
            "direction": "audio_to_speech" if direction == "a2s" else "speech_to_audio",
            "source_audio_file": f"/old/cluster/{source}/original.wav",
            "generated_audio_file": f"/old/cluster/{target}/donor.wav",
            "criteria": {c: {"score": 4, "feedback": "Saved explanation", "raw_response": "Feedback: Saved explanation [RESULT] 4", "runtime_prompt": {"backend_formatted_prompt": "Saved rubric"}} for c in CRITERIA[direction]},
            "criterion_weights": {c: 1.0 for c in CRITERIA[direction]}, "final_score": 4.0,
        }

    def test_both_directions_allow_migrated_prefix_but_require_correct_media(self):
        for direction, source, target in [("a2s", "audio", "speech"), ("s2a", "speech", "audio")]:
            row = self.row(direction)
            validate_judgment(row, direction, f"{source}/original.wav", f"{target}/donor.wav")
            with self.assertRaises(ValueError):
                validate_judgment(row, direction, f"{source}/original.wav", f"{target}/original.wav")
            with self.assertRaises(ValueError):
                validate_judgment(row, direction, f"{target}/original.wav", f"{target}/donor.wav")

    def test_rejects_incompatible_incomplete_or_inconsistent_judgments(self):
        mutations = [
            lambda x: x.update(split="train"),
            lambda x: x.update(status="partial"),
            lambda x: x.update(prompt_version="v5"),
            lambda x: x.update(final_score=5),
            lambda x: x["criteria"].pop("scenario_plausibility"),
            lambda x: x["criteria"]["scenario_plausibility"].update(feedback=""),
            lambda x: x["criteria"]["scenario_plausibility"].update(score=float("nan")),
            lambda x: x["criteria"]["scenario_plausibility"].update(runtime_prompt={}),
        ]
        for mutate in mutations:
            row = copy.deepcopy(self.row())
            mutate(row)
            with self.assertRaises(ValueError):
                validate_judgment(row, "a2s", "audio/original.wav", "speech/donor.wav")

    def test_selected_ids_join_without_row_order_and_reject_duplicates_or_missing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text('\n'.join(json.dumps({"sample_id": i}) for i in ["b", "unselected", "a"]))
            self.assertEqual(set(selected_rows(path, {"a", "b"})), {"a", "b"})
            with self.assertRaises(ValueError):
                selected_rows(path, {"a", "missing"})
            path.write_text('\n'.join(json.dumps({"sample_id": i}) for i in ["a", "a"]))
            with self.assertRaises(ValueError):
                selected_rows(path, {"a"})


if __name__ == "__main__":
    unittest.main()
