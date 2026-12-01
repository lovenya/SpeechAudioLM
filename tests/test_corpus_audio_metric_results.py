from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evaluation.metrics.registry import MetricSpec
from evaluation.runner import _score_summary
from scripts.eval_backend_worker import _audioldm_corpus_metrics, run_audioldm_eval


class CorpusAudioMetricResultTest(unittest.TestCase):
    def test_corpus_score_metadata_preserves_distance_direction(self) -> None:
        for metric in ("fad", "kad", "kl_passt", "inception_score"):
            with self.subTest(metric=metric):
                summary = _score_summary(
                    MetricSpec(name=metric, level="corpus"), {"mean": 1.25}
                )
                self.assertEqual(summary["primary"]["value"], 1.25)
                self.assertEqual(summary["primary"]["aggregation"], "corpus")
                self.assertEqual(
                    summary["primary"]["higher_is_better"], metric == "inception_score"
                )

    def test_inception_nonfinite_result_is_rejected(self) -> None:
        common = {"attempted_count": 2, "passed_count": 2}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            _audioldm_corpus_metrics(
                "inception_score",
                {"inception_score_mean": math.nan, "inception_score_std": math.nan},
                common,
            )

    def test_finite_inception_result_preserves_counts(self) -> None:
        common = {"attempted_count": 50, "passed_count": 49}
        result = _audioldm_corpus_metrics(
            "inception_score",
            {"inception_score_mean": 2.5, "inception_score_std": 0.2},
            common,
        )["inception_score"]
        self.assertEqual(result["mean"], 2.5)
        self.assertEqual(result["std"], 0.2)
        self.assertEqual(result["passed_count"], 49)

    def test_combined_fad_and_inception_use_one_backend_pass(self) -> None:
        helper = Mock()
        helper.main.return_value = {
            "frechet_audio_distance": 1.25,
            "inception_score_mean": 2.5,
            "inception_score_std": 0.2,
        }
        audioldm_eval = types.ModuleType("audioldm_eval")
        audioldm_eval.EvaluationHelper = Mock(return_value=helper)
        torch = types.ModuleType("torch")
        torch.load = Mock()
        torch.device = lambda value: value
        root = Path(tempfile.mkdtemp(prefix="audioldm_combined_test_"))
        rows = [{"row_index": 0, "sample_id": "sample"}]
        payload = {
            "backend": "audioldm_eval",
            "metrics": ["fad", "inception_score"],
            "metric_configs": {
                "fad": {"runtime_home": str(root / "home"), "minimum_valid_corpus_size": 1},
                "inception_score": {"runtime_home": str(root / "home"), "minimum_valid_corpus_size": 1},
            },
            "cache_dir": str(root / "cache"),
            "device": "cuda",
            "rows": rows,
        }
        with (
            patch.dict(sys.modules, {"audioldm_eval": audioldm_eval, "torch": torch}),
            patch("scripts.eval_backend_worker._disable_numba_function_cache"),
            patch(
                "scripts.eval_backend_worker._stage_valid_audio_pairs",
                return_value=(root / "generated", root / "reference", rows, {}),
            ),
        ):
            result = run_audioldm_eval(payload)

        helper.main.assert_called_once()
        self.assertEqual(result["corpus_metrics"]["fad"]["mean"], 1.25)
        self.assertEqual(result["corpus_metrics"]["inception_score"]["mean"], 2.5)
        self.assertEqual(set(result["metric_backends"]), {"fad", "inception_score"})


if __name__ == "__main__":
    unittest.main()
