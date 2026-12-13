import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch


class PruningTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch_pruning"), "requires torch-pruning")
    def test_explicit_selection_does_not_prune_protected_stage_or_report_success(self):
        import torch
        from model_compression.modules import dependency_pruning as pruning

        model = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 1), torch.nn.Conv2d(16, 2, 1))
        config = {"model": {"device": "cpu"}, "compression": {"structured": {
            "protected_stages": [1], "channel_sparsity": 0.5, "pruning_input_size": 8,
        }}}
        with patch.object(pruning, "_stage_candidates", return_value=[(1, model[0])]), \
                self.assertRaisesRegex(ValueError, "没有实际删减参数"):
            pruning.prune_detector_dependency_aware(model, config, Path("."), selected_stages={1})
        self.assertEqual(model[0].out_channels, 16)

    def test_pruning_reports_actual_sparsity(self):
        import torch

        from model_compression.modules.pruning import prune_unstructured

        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
        pruned, metadata = prune_unstructured(model, {"sparsity": 0.5})
        self.assertGreater(metadata["actual_sparsity"], 0.0)
        self.assertEqual(metadata["zero_parameter_count"], sum(int((p == 0).sum()) for p in pruned.parameters()))

    def test_pruned_count_excludes_preexisting_zeros(self):
        import torch
        from model_compression.modules.pruning import prune_unstructured

        model = torch.nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[0., 1., 2., 3.]]))
        _, result = prune_unstructured(model, {"sparsity": 0.5})
        self.assertEqual(result["prunable_parameter_count"], 4)
        self.assertEqual(result["pruned_parameter_count"], 1)
        self.assertEqual(result["zero_parameter_count"], 2)
        with self.assertRaisesRegex(ValueError, "未使任何新权重置零"):
            prune_unstructured(model, {"sparsity": 0.25})


if __name__ == "__main__":
    unittest.main()
