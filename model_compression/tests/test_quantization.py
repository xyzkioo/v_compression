import unittest

from model_compression.modules.quantization import quantize_dynamic_int8


class DynamicQuantizationTests(unittest.TestCase):
    def test_only_newly_converted_layers_are_reported(self):
        import torch

        with self.assertRaisesRegex(ValueError, "未找到"):
            quantize_dynamic_int8(torch.nn.Conv2d(3, 8, 1))
        converted, _ = quantize_dynamic_int8(torch.nn.Linear(4, 4))
        _, metadata = quantize_dynamic_int8(torch.nn.Sequential(converted, torch.nn.Linear(4, 2)))
        self.assertEqual(metadata["quantized_layer_count"], 1)

    def test_standalone_linear_is_quantized(self):
        import torch

        model = torch.nn.Linear(4, 2)
        quantized, metadata = quantize_dynamic_int8(model)
        self.assertEqual(metadata["quantized_layer_count"], 1)
        self.assertEqual(quantized(torch.ones(1, 4)).shape, (1, 2))
        with self.assertRaisesRegex(ValueError, "dtype"):
            quantize_dynamic_int8(model, {"dtype": "float16"})

    def test_counts_recurrent_cells_and_preserves_input(self):
        import torch

        model = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.GRUCell(4, 4), torch.nn.LSTMCell(4, 4)])
        quantized, metadata = quantize_dynamic_int8(model)
        self.assertEqual(metadata["candidate_layer_count"], 3)
        self.assertEqual(metadata["quantized_layer_count"], 3)
        self.assertTrue(model.training)
        self.assertIsInstance(model[0], torch.nn.Linear)
        self.assertEqual(quantized[0].weight().dtype, torch.qint8)
