"""Run from project root with python -B scripts/test_simple_limits.py."""
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import polars as pl
from simple_limits import classify, ROOT

sys.path.insert(0, str(ROOT / "models/lgbm/loss611"))
from portfolio import e


class TestSimpleLimits(unittest.TestCase):
    def test_flags(self):
        frame = pl.DataFrame(dict(stock_code=list("abcdef"), trade_date=["1"]*6,
            trade_status=["交易"]*5+["停牌"], open_price=[10]*6, high_price=[10]*6,
            low_price=[10,10,9,10,10,10], close_price=[10,10,10,10,None,10],
            limit_up=[1,0,1,0,1,1], limit_down=[0,1,0,0,0,0]))
        flags = classify(frame)
        self.assertEqual(flags["simple_limit_up"].to_list(), [True]+[False]*5)
        self.assertEqual(flags["simple_limit_down"].to_list(), [False,True]+[False]*4)

    def test_execution(self):
        prices = np.ones((2,5))*10
        p = SimpleNamespace(n=5, simple_limits=True, dates=[0,1], stocks=np.arange(5),
            op=prices, raw=prices, cl=prices, adv=prices, sectors=["A"],
            index=pd.Series([1,1]), death=np.full(5,9),
            up=np.array([[0]*5,[1,1,0,0,0]],bool),
            down=np.array([[0]*5,[0,0,1,1,0]],bool))
        z=np.zeros(5)
        target=np.array([.1,0,.1,0,.1])
        ctx=(0,1,z.astype(int),np.ones(1),z,z,z,target,z.astype(bool),np.zeros(1),target*5)
        with patch.object(e,"allocate",return_value=target):
            df,_,state,orders=e.simulate(p,[(0,1,ctx)],0,True,(np.array([0.,1.,0.,1.,0.]),80.,z))
        o=orders[0]
        self.assertEqual(o.reason.tolist(),["up","ok","ok","down","ok"])
        self.assertTrue((o.iloc[[0,3]][["filled","commission","slippage"]]==0).all().all())
        np.testing.assert_equal(state[0],[0.,0.,1.,1.,1.])
        np.testing.assert_array_equal(o.filled,[0,-10,10,0,10])
        self.assertAlmostEqual(df.fee[0],.03)
        for side in ("up_buy","up_sell","down_buy","down_sell"):
            blocked = side in ("up_buy","down_sell")
            self.assertEqual(df[side+"_amt"][0],10 if blocked else 0)
            self.assertEqual(df[side+"_n"][0],int(blocked))


if __name__=="__main__":
    unittest.main()
