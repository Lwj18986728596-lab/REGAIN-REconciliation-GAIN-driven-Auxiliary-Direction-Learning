"""Offline checks of the two model adapters with tiny, random local weights."""

import importlib.util
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError, version

import torch

from regain.predictors import Chronos2Predictor, TimesFM25Predictor


def transformers_major():
    try:
        return int(version("transformers").split(".")[0])
    except PackageNotFoundError:
        return 0


class FoundationBackendTest(unittest.TestCase):
    def check_derivatives(self, predictor, length, horizon):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        predictor.eval().requires_grad_(False)
        x = torch.randn(2, length, 3, requires_grad=True)
        with sdpa_kernel(backends=[SDPBackend.MATH]):
            prediction = predictor(x)
            self.assertEqual(tuple(prediction.shape), (2, horizon, 3))
            grad = torch.autograd.grad(prediction.sum(), x, create_graph=True)[0]
            hvp = torch.autograd.grad((grad * torch.randn_like(grad)).sum(), x)[0]
        for t in (prediction, grad, hvp):
            self.assertTrue(torch.isfinite(t).all().item())
            self.assertGreater(t.norm().item(), 0)

    @unittest.skipUnless(
        transformers_major() == 4 and importlib.util.find_spec("chronos"),
        "requires requirements/chronos2.txt",
    )
    def test_chronos_independent_and_grouped(self):
        from chronos.chronos2.config import Chronos2CoreConfig
        from chronos.chronos2.model import Chronos2Model

        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as path:
            torch.manual_seed(101)
            config = Chronos2CoreConfig(
                d_model=16, d_kv=8, d_ff=24, num_layers=1, num_heads=2,
                dropout_rate=0, chronos_config={
                    "context_length": 128, "output_patch_size": 8,
                    "input_patch_size": 8, "input_patch_stride": 8,
                    "quantiles": [0.1, 0.5, 0.9], "use_reg_token": True,
                },
            )
            Chronos2Model(config).save_pretrained(path)
            for mode in ("series", "grouped"):
                with self.subTest(mode=mode):
                    model = Chronos2Predictor(
                        24, 8, 3, model_id=path, local_files_only=True, series_mode=mode,
                    )
                    self.check_derivatives(model, 24, 8)

    @unittest.skipUnless(transformers_major() == 5, "requires requirements/timesfm.txt")
    def test_timesfm_short_context_and_microbatches(self):
        from transformers import TimesFm2_5Config, TimesFm2_5ModelForPrediction

        with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory() as path:
            torch.manual_seed(101)
            config = TimesFm2_5Config(
                context_length=64, horizon_length=8, patch_length=32,
                hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                head_dim=8, num_attention_heads=2, num_key_value_heads=2,
                output_quantile_len=8,
            )
            TimesFm2_5ModelForPrediction(config).save_pretrained(path)
            for length, horizon in ((24, 8), (30, 7)):
                with self.subTest(length=length):
                    model = TimesFM25Predictor(
                        length, horizon, 3, model_id=path, backend="transformers",
                        local_files_only=True, batch_size=4,
                    )
                    row = torch.arange(length, dtype=torch.float32)
                    padded = model._prepare_transformers_context_row(row)
                    self.assertEqual(len(padded), 32)
                    torch.testing.assert_close(padded[-length:], row)
                    self.check_derivatives(model, length, horizon)
