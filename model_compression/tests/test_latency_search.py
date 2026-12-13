import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class LatencySearchTests(unittest.TestCase):
    def test_searches_every_unprotected_stage_and_combines_different_ratios(self):
        from torch import nn
        from model_compression.modules.latency_search import search_detector

        config = {"compression": {"structured": {
            "channel_sparsity": 0, "search_candidates": 1, "protected_stages": [2],
            "channel_round": 8, "max_pruned_layers": 2, "max_map50_95_drop": 0.02,
        }}}
        model = nn.Module()
        model.model = nn.Sequential(*(nn.Conv2d(3, 128, 1) for _ in range(3)))
        original = SimpleNamespace(model=model)

        def prune(candidate, config, run_dir, *, method, calibrate, stage_channels):
            candidate.plan = stage_channels
            records = []
            for index, count in stage_channels.items():
                self.assertEqual(candidate.model[index].out_channels, 128)
                candidate.model[index] = nn.Conv2d(3, 128 - count, 1)
                records.append({"layer_index": index, "channels_pruned": count})
            return candidate, {"pruned_layers": records}

        def evaluate(candidate, name):
            valid = candidate.model.plan.get(0, 0) <= 16
            return {"evaluation_map50_95": 0.79 if valid else 0.60}

        def benchmark(original, candidate):
            plan = candidate.model.plan
            gain = 0.25 if len(plan) == 2 else 0.12 - abs(sum(plan.values()) - (16 if 0 in plan else 48)) / 1000
            return {"paired_gain": gain, "baseline_p95": 10, "candidate_p95": 9}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            module = "model_compression.modules.latency_search"
            with patch(f"{module}._stage_candidates", return_value=list(enumerate(model.model))), \
                    patch(f"{module}._residual_blocks", return_value=[]), \
                    patch(f"{module}.prune_detector_dependency_aware", side_effect=prune):
                winner, metadata = search_detector(original, config, root, 0.8, None, evaluate, benchmark)
            report = json.loads((root / "latency-search.json").read_text(encoding="utf-8"))

        self.assertEqual(winner.model.plan, {0: 16, 1: 48})
        self.assertEqual(metadata["root_channel_reduction"], 0.25)
        self.assertEqual([stage["stage"] for stage in report["stage_sensitivity"]], [0, 1])
        self.assertEqual([entry["requested_ratio"] for entry in report["recommendation"]["stage_plan"]], [0.125, 0.375])
        self.assertTrue(any(entry["status"] == "rejected_accuracy" for entry in report["candidates"]))
        self.assertEqual(sum(entry["phase"] == "combination" for entry in report["candidates"]), 1)
        self.assertEqual([layer.out_channels for layer in original.model.model], [128, 128, 128])

    def test_keeps_winner_only_after_accuracy_and_latency_gates(self):
        from torch import nn
        from model_compression.modules.latency_search import search_detector

        config = {"compression": {"structured": {"search_candidates": 1, "min_latency_gain": 0.05}}}
        for gain, accuracy, p95, accepted in ((0.08, 0.7, 9, True), (0.01, 0.7, 9, False),
                                              (0.08, 0.6, 9, False), (0.08, 0.7, 11, False)):
            with self.subTest(gain=gain, accuracy=accuracy, p95=p95), TemporaryDirectory() as directory:
                model = nn.Module()
                model.model = nn.Sequential(nn.Sequential(nn.Linear(4, 4)))
                original = SimpleNamespace(model=model)
                root = Path(directory)
                benchmark = Mock(return_value={"paired_gain": gain, "baseline_p95": 10, "candidate_p95": p95})
                evaluate = Mock(return_value={"evaluation_map50_95": accuracy})
                with patch("model_compression.modules.latency_search._stage_candidates", return_value=[]), \
                        patch("model_compression.modules.latency_search._residual_blocks", return_value=["model.0.0"]):
                    search = partial(search_detector, original, config, root, 0.7, None, evaluate, benchmark)

                    if accepted:
                        candidate, metadata = search()
                        self.assertIsInstance(candidate.model.model[0][0], nn.Identity)
                        self.assertEqual(metadata["parameter_reduction"], 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "建议保留原模型"):
                            search()
                self.assertIsInstance(original.model.model[0][0], nn.Linear)
                report = json.loads((root / "latency-search.json").read_text(encoding="utf-8"))
                self.assertEqual(report["selected_for_recheck"], "search-1" if accepted else None)
