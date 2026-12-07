import unittest

import numpy as np

from run import execute, tilt


class ExecutionTest(unittest.TestCase):
    def test_blocked_sell_cannot_finance_buy(self):
        units, cash, orders = execute(
            np.array([1., 0.]), 0., np.ones(2), np.array([0., 1.]),
            np.array(["suspended", ""]), .0005, .0003, .0005,
        )
        np.testing.assert_allclose(units, [1., 0.])
        self.assertEqual(cash, 0.)
        self.assertEqual([o["reason"] for o in orders], ["suspended", "cash"])

    def test_fee_once_and_cash_conserved(self):
        units, cash, orders = execute(
            np.array([1., 0.]), 0., np.ones(2), np.array([0., 1.]),
            np.array(["", ""]), .0005, .0003, .0005,
        )
        self.assertAlmostEqual(cash + units.sum() + sum(o["cost"] for o in orders), 1.)
        self.assertGreaterEqual(cash, 0.)
        self.assertEqual(units[0], 0.)

    def test_target_respects_risk_and_weight_caps(self):
        base = np.array([.25] * 4)
        config = dict(max_absolute_active_per_stock=.02, max_target_active_share=.20,
                      annual_target_te=.04, risk_diagonal_shrinkage=.5)
        returns = np.tile([.08, -.08], 30)[:, None] * np.array([[1., .5, -.5, -1.]])
        target, risk = tilt(base, np.arange(4.), returns, config)
        self.assertAlmostEqual(target.sum(), 1.)
        self.assertTrue(np.all(abs(target - base) <= .02 + 1e-12))
        self.assertLessEqual(risk, .04 + 1e-12)
        self.assertGreater(target[-1], base[-1])


if __name__ == "__main__":
    unittest.main()
