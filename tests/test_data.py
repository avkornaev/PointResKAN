import unittest
from unittest.mock import Mock
import numpy as np
from dataset import Scale, inputs


class TestAdapter(unittest.TestCase):
    def test_features_do_not_depend_on_targets(self):
        c = dict(length_m=0.1, x=np.ones((5, 3)), inlet_x=np.full((2, 3), 2.),
                 inlet_v=np.ones((2, 3)))
        s = Scale(-np.ones(4), np.ones(4))
        x, z, _ = inputs(c, s)
        self.assertEqual(z.shape, (2, 7))
        np.testing.assert_allclose(z, [[10, 10, 10, 0, 1, 1, 1]] * 2)
        np.testing.assert_allclose(x, 5)
        c.update(p=np.full((5, 1), np.nan), v=np.full((5, 3), np.nan))
        x, z, idx = inputs(c, s, np.random.default_rng(42), 4, 8)
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(len(set(idx)), 4)
        self.assertEqual(len(z), 8)

    def test_train_only(self):
        data = Mock()
        data.split.return_value = ["a"]
        data.read.return_value = dict(p=np.array([[1], [4]]), v=np.arange(6).reshape(2, 3))
        scale = Scale.fit(data)
        data.split.assert_called_once_with("train")
        np.testing.assert_equal(scale.lo, [1, 0, 1, 2])
        np.testing.assert_equal(scale.hi, [4, 3, 4, 5])
        np.testing.assert_allclose(scale.physical(scale.normalize(scale.hi * 3)), scale.hi * 3)
        np.testing.assert_equal(Scale.restore(scale.as_dict()).lo, scale.lo)
