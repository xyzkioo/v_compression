import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from model_compression.core.run_manager import prepare_run_directory, write_json
from model_compression.core.model_runtime import resolve_device, save_model
from model_compression.core.detection import _isolated_validation_data
from model_compression.run_model_compression import _RunState, _build_summary, _run_comparison


class RunLayoutTests(unittest.TestCase):
    def test_comparison_without_models_fails(self):
        with self.assertRaisesRegex(ValueError, "没有可对比"):
            _run_comparison(_RunState())

    def test_classification_latency_uses_median_and_nearest_rank_p95(self):
        from torch.nn import Identity
        from model_compression.core.model_runtime import benchmark_model_call

        for samples, median, p95 in [([1, 2, 9], 2, 9), ([1, 3], 2, 3)]:
            ticks = [t for ms in samples for t in (0, ms / 1000)]
            with patch("model_compression.core.model_runtime.time.perf_counter", side_effect=ticks):
                result = benchmark_model_call(Identity(), {"warmup": 0, "repeats": len(samples), "input_size": 4}, device="cpu")
            self.assertAlmostEqual(result["latency_p50_ms"], median)
            self.assertAlmostEqual(result["latency_p95_ms"], p95)
        with self.assertRaisesRegex(ValueError, "repeats"):
            benchmark_model_call(Identity(), {"repeats": 0}, device="cpu")

    def test_adhoc_runs_do_not_share_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {"run": {"root": tmp, "enabled": False}}
            first = prepare_run_directory(config)
            write_json(first / "summary.json", {"run": 1})
            second = prepare_run_directory(config)
            self.assertNotEqual(first, second)
            self.assertEqual(second.parent, Path(tmp).resolve())
            self.assertTrue((second / "artifacts/quantization").is_dir())
            self.assertFalse((second / "summary.json").exists())
            self.assertEqual(json.loads((first / "summary.json").read_text(encoding="utf-8")), {"run": 1})

    def test_run_state_uses_latest_artifact_for_sequential_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original.pt"
            compressed = root / "compressed.pt"
            original.write_bytes(b"original")
            compressed.write_bytes(b"compressed")
            state = _RunState()
            base = state.add_version(
                name="base", artifact=original, parent_version_id=None,
                run_id="run1", method="baseline",
            )
            state.advance(base["id"])
            latest = state.add_version(
                name="compressed", artifact=compressed, parent_version_id=base["id"],
                run_id="run1", method="unstructured_l1",
            )
            state.advance(latest["id"])

            version_id, artifact = state.current(original)

            self.assertEqual(version_id, latest["id"])
            self.assertEqual(artifact, str(compressed.resolve()))
            self.assertEqual([item["id"] for item in state.lineage()], [latest["id"], base["id"]])

    def test_validation_dataset_mirror_keeps_label_cache_inside_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "dataset" / "images" / "val"
            labels = root / "dataset" / "labels" / "val"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            (images / "a.jpg").write_bytes(b"image")
            (labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            data = root / "dataset" / "data.yaml"
            data.write_text("path: .\nval: images/val\nnames: [cat]\n", encoding="utf-8")
            run_dir = root / "run1"

            isolated = _isolated_validation_data(data, run_dir, "val")

            self.assertEqual(isolated, run_dir / "_input" / "data.yaml")
            self.assertTrue((run_dir / "_input" / "dataset" / "images" / "val").exists())
            self.assertTrue((run_dir / "_input" / "dataset" / "labels" / "val").exists())
            self.assertFalse((labels.parent / "val.cache").exists())

    def test_validation_mirror_keeps_same_named_samples_in_different_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("images", "labels"):
                for split in ("a", "b"):
                    folder = root / kind / split
                    folder.mkdir(parents=True)
                    (folder / ("x.jpg" if kind == "images" else "x.txt")).write_text(split)
            data = root / "data.yaml"
            data.write_text("val: [images/a, images/b]\nnames: [cat]\n", encoding="utf-8")
            _isolated_validation_data(data, root / "run", "val")
            dataset = root / "run/_input/dataset"
            for index, expected in enumerate(("a", "b")):
                self.assertEqual((dataset / f"images/val/{index}/x.jpg").read_text(), expected)
                self.assertEqual((dataset / f"labels/val/{index}/x.txt").read_text(), expected)
            with self.assertRaisesRegex(ValueError, "运行目录"):
                _isolated_validation_data(data, root / "images/a/run", "val")

    def test_image_list_mirror_only_copies_selected_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "labels").mkdir()
            for name in ("selected", "other"):
                (root / f"images/{name}.png").write_bytes(b"input")
                (root / f"labels/{name}.txt").write_bytes(b"labels")
            (root / "val.txt").write_text("./images/selected.png\n", encoding="utf-8")
            data = root / "data.yaml"
            data.write_text("val: val.txt\nnames: [cat]\n", encoding="utf-8")
            _isolated_validation_data(data, root / "run", "val")
            mirror = root / "run/_input/dataset"
            self.assertEqual([p.name for p in mirror.rglob("*.png")], ["selected.png"])
            self.assertEqual([p.name for p in mirror.rglob("*.txt")], ["selected.txt"])

    def test_test_split_mirror_preserves_relative_train_and_val_sources(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            for kind in ("images", "labels"):
                for split in ("train", "val", "test"):
                    (dataset / kind / split).mkdir(parents=True)
            data = dataset / "data.yaml"
            original = "path: .\ntrain: [images/train]\nval: images/val\ntest: images/test\nnames: [cat]\n"
            data.write_text(original, encoding="utf-8")
            run_dir = root / "run"

            snapshot = _isolated_validation_data(data, run_dir, "test")
            config = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
            self.assertEqual(Path(config["path"]), dataset)
            self.assertEqual(config["train"], ["images/train"])
            self.assertEqual(config["val"], "images/val")
            self.assertEqual(Path(config["test"]), run_dir / "_input" / "dataset" / "images" / "test")
            self.assertTrue(Path(config["test"]).is_dir())
            self.assertEqual(data.read_text(encoding="utf-8"), original)

    def test_explicit_run_directory_cannot_overwrite_old_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "run1"
            target.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_run_directory({"run": {"root": tmp}}, target)

    def test_absolute_run_directory_does_not_create_configured_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            configured_root = Path(tmp) / "bundle" / "runs"
            target = Path(tmp) / "user" / "run1"
            self.assertEqual(prepare_run_directory({"run": {"root": str(configured_root)}}, target), target)
            self.assertFalse(configured_root.exists())

    def test_failed_json_write_preserves_previous_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "summary.json"
            target.write_text("old", encoding="utf-8")
            with patch("model_compression.core.run_manager.json.dump", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    write_json(target, {"new": True})
            self.assertEqual(target.read_text(encoding="utf-8"), "old")

    def test_failed_model_save_preserves_previous_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "model.pt"
            target.write_bytes(b"old")

            def fail_after_partial(_model, path):
                Path(path).write_bytes(b"partial")
                raise OSError("disk full")

            with patch("model_compression.core.model_runtime.require_torch", return_value=type("Torch", (), {"save": staticmethod(fail_after_partial)})()):
                with self.assertRaises(OSError):
                    save_model(object(), target)
            self.assertEqual(target.read_bytes(), b"old")

    def test_explicit_cuda_does_not_silently_use_cpu(self):
        with patch("torch.cuda.is_available", return_value=False):
            for device in ("cuda:0", "0", 0):
                with self.subTest(device=device), self.assertRaisesRegex(RuntimeError, "CUDA"):
                    resolve_device(device)
            self.assertEqual(str(resolve_device("auto")), "cpu")

    def test_prepare_run_creates_only_shared_layout_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = prepare_run_directory({"run": {"root": tmp, "name": "auto"}})
            self.assertIsNotNone(run_dir)
            assert run_dir is not None
            self.assertTrue((run_dir / "artifacts" / "structured_pruning").is_dir())
            self.assertTrue((run_dir / "artifacts" / "unstructured_pruning").is_dir())
            self.assertFalse((run_dir / "run_info.json").exists())

    def test_summary_is_flat_and_omits_internal_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            artifact = run_dir / "artifacts" / "unstructured_pruning" / "model.pt"
            artifact.parent.mkdir(parents=True)
            artifact.write_bytes(b"model")
            summary = _build_summary(
                {"model": {"name": "demo", "task": "classify", "adapter": "torch", "weights": "/input/model.pt"}},
                run_dir,
                "run1",
                {"baseline.evaluate": True, "compression.prune.unstructured": True},
                [
                    {"module": "baseline.evaluate", "status": "succeeded", "metrics": {"evaluation_accuracy": 0.8}},
                    {"module": "compression.prune.unstructured", "status": "succeeded",
                     "version_id": "v-1", "parent_version_id": "v-0",
                     "artifact": {"path": str(artifact), "size_bytes": 5, "sha256": "secret"},
                     "metadata": {"actual_sparsity": 0.3, "version_id": "v-1"}},
                ],
                [],
                "now",
            )
            payload = json.dumps(summary, ensure_ascii=False)
            self.assertIn("unstructured_pruning", summary)
            self.assertIn("artifacts/unstructured_pruning/model.pt", payload)
            self.assertNotIn("sha256", payload)
            self.assertNotIn("parent_version_id", payload)
            self.assertNotIn("version_id", payload)

    def test_export_summary_retains_verification_and_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "file.pt"
            model.write_bytes(b"model")
            artifact = {"path": str(model), "size_bytes": 5}
            results = [
                {"module": "compression.prune.unstructured", "status": "succeeded", "artifact": artifact},
                {"module": "artifact.export", "status": "succeeded", "artifact": artifact, "verification": {"reload": True}},
            ]
            selected = dict.fromkeys((item["module"] for item in results), True)
            summary = _build_summary({}, root, "run", selected, results, [], "now")
            self.assertEqual(summary["multi_processing"]["verification"], {"reload": True})
            self.assertEqual(summary["unstructured_pruning"]["metrics"]["file_size_bytes"], 5)

    def test_multi_processing_uses_last_transform_artifact_even_with_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.pt"
            final = root / "reduced.pt"
            first.write_bytes(b"first")
            final.write_bytes(b"final model")
            results = [
                {"module": "compression.quantize.dynamic_int8", "status": "succeeded", "artifact": {"path": str(first)}},
                {"module": "compression.prune.unstructured", "status": "succeeded", "artifact": {"path": str(final)}},
                {"module": "comparison.report", "status": "succeeded", "versions": []},
            ]
            selected = dict.fromkeys((result["module"] for result in results), True)
            summary = _build_summary({}, root, "run1", selected, results, [], "now")
            multi = summary["multi_processing"]
            self.assertEqual(multi["metrics"]["final_stage"], "compression.prune.unstructured")
            self.assertEqual((root / multi["artifact"]).read_bytes(), b"final model")

            final.unlink()
            summary = _build_summary({}, root, "run1", selected, results, [], "now")
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["multi_processing"]["status"], "failed")
            self.assertIn("reduced.pt", summary["errors"][0])


if __name__ == "__main__":
    unittest.main()
