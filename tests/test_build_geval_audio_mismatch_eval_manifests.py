from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.build_geval_audio_mismatch_eval_manifests import build_manifests


class MismatchEvalManifestBuilderTest(unittest.TestCase):
    def test_crosses_anchor_input_with_donor_output_in_both_directions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for subdir in ("audio", "speech"):
                (root / subdir).mkdir()
            for sample_id in ("anchor", "donor"):
                (root / "audio" / f"{sample_id}.wav").write_bytes(b"RIFF....WAVE")
                (root / "speech" / f"{sample_id}.wav").write_bytes(b"RIFF....WAVE")
            anchor = self._row("anchor", "A train passes", "The train is arriving")
            donor = self._row("donor", "A dog barks", "The dog wants a walk")
            mapping = [{
                "original_audio_id": "anchor",
                "original_speech_id": "anchor",
                "mismatched_audio_id": "donor",
                "mismatched_speech_id": "donor",
                "original_audio_caption": anchor["audio_cap"],
                "original_speech_transcript": anchor["speech_text"],
                "mismatched_audio_caption": donor["audio_cap"],
                "mismatched_speech_transcript": donor["speech_text"],
            }]
            result = build_manifests(
                mapping=mapping,
                a2s_by_id={"anchor": anchor, "donor": donor},
                s2a_by_id={"anchor": anchor, "donor": donor},
                dataset_root=root,
            )

        a2s = result["a2s"][0]
        s2a = result["s2a"][0]
        matched_a2s = result["a2s_matched"][0]
        matched_s2a = result["s2a_matched"][0]
        self.assertEqual(a2s["sample_id"], "anchor")
        self.assertEqual(a2s["source"]["audio_file"], "audio/anchor.wav")
        self.assertTrue(a2s["output_file"].endswith("speech/donor.wav"))
        self.assertEqual(s2a["source"]["speech_file"], "speech/anchor.wav")
        self.assertTrue(s2a["output_file"].endswith("audio/donor.wav"))
        self.assertEqual(a2s["mismatch_provenance"]["donor_sample_id"], "donor")
        self.assertTrue(matched_a2s["output_file"].endswith("speech/anchor.wav"))
        self.assertTrue(matched_s2a["output_file"].endswith("audio/anchor.wav"))
        self.assertEqual(
            matched_a2s["pair_control_provenance"]["pairing"],
            "original_matched_control",
        )

    @staticmethod
    def _row(sample_id: str, caption: str, transcript: str) -> dict[str, str]:
        return {
            "sample_id": sample_id,
            "audio_file": f"audio/{sample_id}.wav",
            "speech_file": f"speech/{sample_id}.wav",
            "audio_cap": caption,
            "speech_text": transcript,
        }


if __name__ == "__main__":
    unittest.main()
