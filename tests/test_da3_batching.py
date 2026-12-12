import unittest
from types import SimpleNamespace

import torch

from espada_pipeline.perception.segmentation.core import _install_da3_independent_batching


class SkyThreshold:
    """Controlled sky operation that would couple inputs in a true batch."""

    def _process_mono_sky_estimation(self, output):
        output["depth"] = output["depth"].clamp(max=output["depth"].mean())
        return output


class Da3BatchingTest(unittest.TestCase):
    def assert_independent_sky(self, branch):
        depths = torch.tensor([[[[1.0, 3.0]]], [[[20.0, 40.0]]]])
        result = branch._process_mono_sky_estimation({"depth": depths})
        torch.testing.assert_close(result["depth"], torch.tensor([[[[1.0, 2.0]]], [[[20.0, 30.0]]]]))

    def test_single_backbone_preserves_per_image_sky_processing(self):
        standalone = SkyThreshold()
        _install_da3_independent_batching(SimpleNamespace(model=standalone))
        self.assert_independent_sky(standalone)

    def test_nested_backbones_keep_per_image_sky_and_alignment_hooks(self):
        nested = SimpleNamespace(
            da3=SkyThreshold(),
            da3_metric=SkyThreshold(),
            _apply_metric_scaling=lambda output, auxiliary: output,
            _apply_depth_alignment=lambda output, auxiliary: output,
            _handle_sky_regions=lambda output, auxiliary: output,
        )
        _install_da3_independent_batching(SimpleNamespace(model=nested))
        self.assert_independent_sky(nested.da3)
        self.assert_independent_sky(nested.da3_metric)
        self.assertTrue(hasattr(nested, "_espada_original_depth_alignment"))
