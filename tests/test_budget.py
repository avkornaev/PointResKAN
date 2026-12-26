import unittest
from budget import budget


class BudgetTests(unittest.TestCase):
    def test_default_and_conditional_estimate(self):
        ours = budget()
        self.assertEqual(ours["updates_per_epoch"], 25)
        self.assertEqual(ours["total_updates"], 125_000)
        self.assertEqual(ours["updates_lr_4e_4"], 62_500)
        self.assertEqual(ours["updates_lr_1e_4"], 62_500)
        self.assertEqual(budget(5000, 3200)["total_updates"], 2_000_000)

    def test_boundary_and_partial_batch(self):
        self.assertEqual(budget(2500)["updates_lr_1e_4"], 0)
        self.assertEqual(budget(2501)["updates_lr_1e_4"], 25)
        self.assertEqual(budget(1, 9)["total_updates"], 2)
        with self.assertRaises(ValueError):
            budget(0)
