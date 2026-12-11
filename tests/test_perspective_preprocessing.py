import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from espada_pipeline.perception.segmentation import PerspectiveFieldsEstimator


class PerspectivePreprocessingTest(unittest.TestCase):
    def test_downsampling_preserves_model_augmentation_and_channel_order(self):
        pixels = np.zeros((9, 7, 3), dtype=np.uint8)
        pixels[1::2, 1::2, 0] = 255
        pixels[:, :, 2] = 20
        image = Image.fromarray(pixels)

        def resize(values):
            return np.asarray(Image.fromarray(values).resize((3, 4), Image.Resampling.BILINEAR))

        estimator = PerspectiveFieldsEstimator.__new__(PerspectiveFieldsEstimator)
        estimator.device = torch.device("cpu")
        estimator.model = SimpleNamespace(aug=SimpleNamespace(new_w=3, new_h=4, apply_image=resize))

        for color_order, sources in (("RGB", pixels), ("BGR", pixels[:, :, ::-1])):
            with self.subTest(color_order=color_order):
                estimator.model.input_format = color_order
                tensor, height, width = estimator._preprocess(image)
                expected = resize(sources).transpose(2, 0, 1)[None]
                self.assertEqual((height, width), (9, 7))
                np.testing.assert_array_equal(tensor.numpy(), expected)
