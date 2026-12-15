import unittest

import numpy as np

from model import design, fit_hidden


class HiddenLayerTest(unittest.TestCase):
    def test_fitted_layer_is_deterministic_and_preserves_direct_inputs(self):
        x = np.random.default_rng(7).normal(size=(128, 3))
        y = x[:, 0] * x[:, 1]
        settings = dict(seed=7, epochs=2, batch_size=32, learning_rate=0.003, weight_decay=0.01)
        weight, bias = fit_hidden(x, y, 8, settings)
        result = design(x, weight, bias)
        self.assertEqual(result.shape, (128, 11))
        np.testing.assert_array_equal(result[:, :3], x)
        self.assertTrue(np.all(np.abs(result[:, 3:]) <= 1))
        np.testing.assert_array_equal(result, design(x, *fit_hidden(x, y, 8, settings)))


if __name__ == '__main__':
    unittest.main()
