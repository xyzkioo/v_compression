import tempfile
import unittest
from pathlib import Path


class DistillationTests(unittest.TestCase):
    def test_empty_or_nonfinite_epoch_never_publishes_a_checkpoint(self):
        import torch
        from model_compression.modules.distillation import train_distillation

        invalid = [(torch.full((1, 2), float("nan")), torch.tensor([0]))]
        for batches, message in (([], "训练样本"), (invalid, "损失")):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, message):
                    train_distillation(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), batches,
                                       device="cpu", output_dir=tmp)
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_validation_failure_and_absent_validation_are_distinct(self):
        import torch
        from model_compression.core.model_runtime import evaluate_classification
        from model_compression.modules.distillation import train_distillation

        model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "样本"):
            evaluate_classification(model, [], device="cpu")
        with self.assertRaisesRegex(ValueError, "损失"):
            evaluate_classification(model, [(torch.full((1, 2), float("nan")), torch.tensor([1]))], device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "best.pt"
            old.write_bytes(b"old")
            result = train_distillation(model, torch.nn.Linear(2, 2), [(torch.ones(1, 2), torch.tensor([0]))],
                                        device="cpu", output_dir=tmp)
            self.assertIsNone(result["best_checkpoint"])
            self.assertEqual(old.read_bytes(), b"old")
            self.assertTrue(Path(result["last_checkpoint"]).is_file())

    def test_student_factory_restores_wrapped_module_weights(self):
        import torch
        from unittest.mock import patch
        from model_compression.core.model_runtime import load_model

        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "student.pt"
            original = torch.nn.Linear(3, 2)
            config = {"weights": weights, "factory": "student:build", "force_factory": True}
            for key in ("model", "ema", "module"):
                torch.save({key: original}, weights)
                rebuilt = torch.nn.Linear(3, 2)
                with self.subTest(key=key), patch("model_compression.core.model_runtime.load_factory", return_value=rebuilt):
                    student, _ = load_model(config, device="cpu")
                    self.assertIs(student, rebuilt)
                    torch.testing.assert_close(student.weight, original.weight)

    def test_validation_loader_keeps_training_class_indices(self):
        from PIL import Image
        from model_compression.core.model_runtime import build_dataloaders

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative in ("train/cat", "train/dog", "val/dog"):
                folder = root / relative
                folder.mkdir(parents=True)
                Image.new("RGB", (4, 4)).save(folder / "sample.png")
            config = {"dataset": {"train": root / "train", "val": root / "val"}, "input_size": [4, 4]}
            train, val = build_dataloaders(config)
            self.assertEqual(val.dataset.class_to_idx, train.dataset.class_to_idx)
            self.assertEqual(next(iter(val))[1].tolist(), [1])

            unknown = root / "val" / "bird"
            unknown.mkdir()
            Image.new("RGB", (4, 4)).save(unknown / "sample.png")
            with self.assertRaisesRegex(ValueError, "bird"):
                build_dataloaders(config)

    def test_loss_matches_weighted_ce_and_kl(self):
        import torch
        import torch.nn.functional as F

        from model_compression.modules.distillation import distillation_loss

        student = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
        teacher = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
        labels = torch.tensor([1, 0])
        temperature, alpha = 2.0, 0.25
        expected = (1 - alpha) * F.cross_entropy(student, labels) + alpha * temperature**2 * F.kl_div(
            F.log_softmax(student / temperature, dim=1),
            F.softmax(teacher / temperature, dim=1),
            reduction="batchmean",
        )
        actual = distillation_loss(student, teacher, labels, temperature=temperature, alpha=alpha)
        self.assertTrue(torch.allclose(actual, expected))

    def test_invalid_temperature_is_rejected(self):
        from model_compression.modules.distillation import validate_distillation_config

        for temperature in (0, float("inf"), float("nan")):
            with self.subTest(temperature=temperature), self.assertRaises(ValueError):
                validate_distillation_config({"temperature": temperature})


if __name__ == "__main__":
    unittest.main()
