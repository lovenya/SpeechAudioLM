from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_filtered_cascaded_eval_manifests import main


class FilteredCascadeManifestTest(unittest.TestCase):
    def fixture(self, root: Path) -> argparse.Namespace:
        source = [
            {"sample_id": "a", "row_index": 7, "status": "error", "output": None,
             "error": {"type": "GenerationFailure", "message": "failed"}},
            {"sample_id": "extra", "row_index": 8, "status": "success"},
            {"sample_id": "b", "row_index": 9, "status": "success",
             "input": {"audio_cap": "stale caption"},
             "output": {"speech_file": "generated/b.wav"}},
        ]
        split = [
            {"audio_file": f"audio/{sample}.wav", "audio_cap": f"scene {sample}"}
            for sample in ("b", "missing", "a")
        ]
        args = argparse.Namespace(
            source_manifest=root / "source.jsonl", split_manifest=root / "split.jsonl",
            output=root / "filtered.jsonl", report=root / "report.json",
            stage="t2s", model="fixture", overwrite=False,
        )
        for path, rows in ((args.source_manifest, source), (args.split_manifest, split)):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return args

    def run_main(self, args: argparse.Namespace) -> None:
        with (
            patch("scripts.prepare_filtered_cascaded_eval_manifests.parse_args", return_value=args),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main()

    def test_alignment_preserves_split_order_missing_rows_and_source_failures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.fixture(root)
            source_before = args.source_manifest.read_bytes()
            self.run_main(args)
            rows = [json.loads(line) for line in args.output.read_text().splitlines()]
            report = json.loads(args.report.read_text())
            self.assertEqual([row["sample_id"] for row in rows], ["b", "missing", "a"])
            self.assertEqual([row["row_index"] for row in rows], [0, 1, 2])
            self.assertEqual([row["source_row_index"] for row in rows], [9, None, 7])
            self.assertEqual([row["status"] for row in rows], ["success", "error", "error"])
            self.assertEqual(rows[0]["input"]["audio_cap"], "scene b")
            self.assertEqual(rows[0]["output"]["speech_file"], str(root / "generated/b.wav"))
            self.assertIsNone(rows[1]["output"])
            self.assertEqual(rows[1]["error"]["type"], "MissingSourceRowError")
            self.assertEqual(rows[2]["error"]["type"], "GenerationFailure")
            self.assertEqual(report["output_row_count"], 3)
            self.assertEqual(report["successful_count"], 1)
            self.assertEqual(report["missing_source_sample_ids"], ["missing"])
            self.assertEqual(report["failed_source_sample_ids"], ["a"])
            self.assertEqual(report["extra_source_count"], 1)
            self.assertTrue(report["sample_order_matches_split"])
            self.assertEqual(args.source_manifest.read_bytes(), source_before)

    def test_duplicate_ids_are_rejected_without_publishing_outputs(self) -> None:
        for field in ("source_manifest", "split_manifest"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                args = self.fixture(Path(directory))
                path = getattr(args, field)
                first = path.read_text().splitlines()[0]
                path.write_text(first + "\n" + first + "\n")
                with self.assertRaises((ValueError, SystemExit)):
                    self.run_main(args)
                self.assertFalse(args.output.exists())
                self.assertFalse(args.report.exists())

    def test_existing_outputs_are_preserved_without_overwrite(self) -> None:
        for field in ("output", "report"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                args = self.fixture(Path(directory))
                path = getattr(args, field)
                path.write_text("existing")
                with self.assertRaisesRegex(SystemExit, "already exists"):
                    self.run_main(args)
                self.assertEqual(path.read_text(), "existing")


if __name__ == "__main__":
    unittest.main()
