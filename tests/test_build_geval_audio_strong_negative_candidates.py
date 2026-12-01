from __future__ import annotations

import unittest

from scripts.build_geval_audio_strong_negative_candidates import (
    _family_lookup,
    _normalize_token,
    _tokens,
    _valid_cross_pair,
)


class StrongNegativeCandidateBuilderTest(unittest.TestCase):
    def test_token_normalization_supports_explicit_grounding(self) -> None:
        self.assertEqual(_normalize_token("goats"), "goat")
        self.assertEqual(_normalize_token("batteries"), "battery")
        self.assertEqual(_tokens("The goats make loud noises"), {"goat"})

    def test_family_lookup_rejects_duplicate_class_membership(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple scene families"):
            _family_lookup({"one": ["shared"], "two": ["shared"]})

    def test_cross_pair_requires_allowed_families_and_disjoint_semantics(self) -> None:
        anchor = self._row(
            sample_id="anchor",
            family="transport",
            class_name="road_vehicle_traffic",
            caption="A motorcycle engine idles",
            speech="Check the motorcycle mirrors",
            tags=["Motorcycle", "Engine"],
        )
        donor = self._row(
            sample_id="donor",
            family="household_office",
            class_name="indoor_household",
            caption="Food sizzles in a pan",
            speech="Flip the food in the pan",
            tags=["Sizzle", "Frying (food)"],
        )
        matching = {
            "require_different_primary_audio_class": True,
            "require_zero_cross_grounding_term_overlap": True,
            "require_zero_retained_audio_tag_overlap": True,
            "maximum_speech_word_count_difference": 8,
            "require_same_speaker_gender": True,
            "prefer_same_speaker_emotion": True,
            "keep_anchor_and_donor_sets_disjoint": True,
        }
        self.assertTrue(
            _valid_cross_pair(
                anchor,
                donor,
                allowed_family_pairs={frozenset(("transport", "household_office"))},
                matching=matching,
                used_donors=set(),
                selected_anchor_ids=set(),
            )
        )
        donor["speech_text"] = "Check the motorcycle before cooking"
        self.assertFalse(
            _valid_cross_pair(
                anchor,
                donor,
                allowed_family_pairs={frozenset(("transport", "household_office"))},
                matching=matching,
                used_donors=set(),
                selected_anchor_ids=set(),
            )
        )

    @staticmethod
    def _row(
        *,
        sample_id: str,
        family: str,
        class_name: str,
        caption: str,
        speech: str,
        tags: list[str],
    ) -> dict:
        return {
            "sample_id": sample_id,
            "scene_family": family,
            "primary_audio_class": class_name,
            "audio_cap": caption,
            "speech_text": speech,
            "retained_audio_tags": tags,
            "speech_word_count": len(speech.split()),
        }


if __name__ == "__main__":
    unittest.main()
