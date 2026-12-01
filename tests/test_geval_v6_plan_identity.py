from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project_paths import DEFAULT_CONFIG_PATH, dataset_path, resolve_config_value
from scripts import prepare_geval_audio_v6_resume_plan as resume
from scripts.prepare_geval_audio_v6_plausibility_shards import write_shards
from scripts.run_geval_audio_v6_plausibility_task import evaluate_command


class GevalV6PlanIdentityTest(unittest.TestCase):
    def worker(self, label: str = "worker") -> dict:
        return {
            "label": label, "row_count": 2, "direction": "a2s", "stage": "t2s",
            "model": "cascaded", "dataset": "ttas", "split": "test",
            "metric": "geval_audio_plausibility", "evaluated_run_id": label,
            "eval_run_id": "selected", "manifest": "fixture.jsonl",
        }

    def output(self, root: Path, worker: dict, run_id: str, counts: dict) -> None:
        directory = resume.metric_output_parent(worker, root) / run_id
        backend = directory / "artifacts/dedicated-script" / worker["metric"]
        backend.mkdir(parents=True)
        rows = "{}\n" * worker["row_count"]
        (directory / "manifest.jsonl").write_text(rows)
        (backend / "output.jsonl").write_text(rows)
        (backend / "summary.json").write_text(json.dumps({"status_counts": counts}))

    def test_explicit_eval_identity_is_used_without_latest_directory_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = self.worker()
            self.output(root, worker, "selected", {"complete": 1, "pending": 1})
            self.output(root, worker, "zzz-unrelated", {"complete": 2})
            selected = resume.inspect_worker(worker, root)
            self.assertEqual(selected["eval_run_id"], "selected")
            self.assertEqual(selected["complete_rows"], 1)
            self.assertEqual(selected["pending_rows"], 1)
            missing = resume.inspect_worker({**worker, "eval_run_id": "absent"}, root)
            self.assertIsNone(missing["eval_dir"])
            self.assertEqual(missing["backend_rows"], 0)
            legacy = resume.inspect_worker({**worker, "eval_run_id": None}, root)
            self.assertEqual(legacy["eval_run_id"], "zzz-unrelated")

    def test_resume_plan_retries_backend_pending_rows_despite_complete_top_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pending = self.worker("pending")
            complete = self.worker("complete")
            self.output(root / "evals", pending, "selected", {"complete": 1, "pending": 1})
            self.output(root / "evals", complete, "selected", {
                "complete": 1, "complete_with_abstention": 1,
            })
            source = root / "source.json"
            source.write_text(json.dumps({
                "run_group": "original", "tasks": [{
                    "task_index": 3, "workers": [pending, complete],
                }],
            }))
            args = argparse.Namespace(
                source_task_plan=source, run_group="retry", output_root=root / "plans",
                eval_output_root=root / "evals", workers_per_task=4, overwrite=False,
            )
            with patch.object(resume, "parse_args", return_value=args):
                with contextlib.redirect_stdout(io.StringIO()):
                    resume.main()
            plan_root = root / "plans/retry"
            plan = json.loads((plan_root / "partial_resume_task_plan.json").read_text())
            self.assertEqual(plan["worker_count"], 1)
            self.assertEqual(plan["skipped_complete_count"], 1)
            worker = plan["tasks"][0]["workers"][0]
            self.assertEqual(worker["label"], "pending")
            self.assertEqual(worker["eval_run_id"], "selected")
            self.assertEqual(worker["existing_complete_rows"], 1)
            self.assertEqual(worker["existing_pending_rows"], 1)
            self.assertEqual(worker["retry_of_task_index"], 3)
            restart = json.loads((plan_root / "restart_empty_task_plan.json").read_text())
            self.assertEqual(restart["worker_count"], 0)

    def test_shards_retain_target_run_and_distinct_eval_ids_through_cli(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"sample_id": sample} for sample in ("a", "b", "c")]
            workers = []
            collection = write_shards(
                run_root=root, run_group="judge", source_scope="cascaded", split="test",
                direction="a2s", stage="t2s", rows=rows, shard_size=2, workers=workers,
                inspect_samples_by_id={row["sample_id"]: row for row in rows},
                source_manifest="source.jsonl", evaluated_run_id="generation-run",
                eval_run_id_prefix="judge_a2s",
            )
            self.assertEqual(collection["shard_count"], 2)
            self.assertEqual([worker["row_count"] for worker in workers], [2, 1])
            observed = []
            args = argparse.Namespace(
                metrics_config="metrics.json", output_root=root / "evals",
                cache_dir=root / "cache", device="cuda",
            )
            for index, worker in enumerate(workers):
                self.assertEqual(worker["evaluated_run_id"], "generation-run")
                self.assertEqual(worker["eval_run_id"], f"judge_a2s_shard_{index:03d}")
                manifest = Path(worker["manifest"])
                subset = [json.loads(line) for line in manifest.read_text().splitlines()]
                observed.extend(subset)
                inspect = json.loads(manifest.with_name("inspect.json").read_text())
                self.assertEqual(inspect["samples"], subset)
                command = evaluate_command(worker, args)
                self.assertEqual(command[command.index("--evaluated-run-id") + 1], "generation-run")
                self.assertEqual(command[command.index("--eval-run-id") + 1], worker["eval_run_id"])
            self.assertEqual(observed, rows)

    def test_current_dataset_paths_and_placeholders_resolve_consistently(self) -> None:
        root = DEFAULT_CONFIG_PATH.parent.parent
        with patch.dict(os.environ, {}, clear=True):
            registry = json.loads(DEFAULT_CONFIG_PATH.read_text())
            resolved = resolve_config_value(registry)
            self.assertNotRegex(json.dumps(resolved), r"\{[a-z_]+(?::[^}]+)?\}")
            dataset = json.loads((root / "configs/ttas_dataset.json").read_text())
            self.assertEqual(Path(dataset["dataset_root"]), dataset_path("ttas"))
            self.assertEqual(dataset["dataset_root"], registry["dataset"]["dataset_root"])
            for direction in ("a2s", "s2a"):
                path = root / f"configs/ttas_clean_v2_{direction}_dataset.json"
                clean = resolve_config_value(json.loads(path.read_text()))
                self.assertEqual(clean["dataset_root"], dataset["dataset_root"])
            metrics = resolve_config_value(json.loads((root / "configs/eval_metrics.json").read_text()))
            self.assertNotRegex(json.dumps(metrics), r"\{[a-z_]+(?::[^}]+)?\}")


if __name__ == "__main__":
    unittest.main()
