import os
import unittest
from unittest.mock import patch, Mock
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from trendlabs.alpaca_daily import fetch_daily, decision_bars
from trendlabs.news import evaluate

class AlpacaDailyTests(unittest.TestCase):
    def test_strict_read_only_market_bars_and_decision_time(self):
        response=Mock(status_code=200)
        response.json.return_value={"bars":[{"t":"2020-01-02T05:00:00Z","o":100,"h":105,"l":99,"c":102,"v":1000}]}
        with patch.dict(os.environ,{"ALPACA_API_KEY":"fixture","ALPACA_API_SECRET":"fixture"}), patch('trendlabs.alpaca_daily.requests.get',return_value=response) as get:
            bars=fetch_daily('QQQ','2020-01-01','2020-01-03')
            self.assertEqual(get.call_args.args[0],'https://data.alpaca.markets/v2/stocks/QQQ/bars')
            self.assertFalse(get.call_args.kwargs['allow_redirects'])
        self.assertEqual(bars.source.tolist(),['alpaca:iex'])
        self.assertEqual(pd.Timestamp(decision_bars(bars).ts.iloc[0]),pd.Timestamp('2020-01-03T00:00Z'))
    def test_missing_keys_fails_before_network(self):
        with patch.dict(os.environ,{},clear=True),patch('trendlabs.alpaca_daily.requests.get') as get:
            with self.assertRaises(RuntimeError): fetch_daily('QQQ','2020-01-01','2020-01-03')
            get.assert_not_called()
    def test_no_fallback_on_denial(self):
        with patch.dict(os.environ,{"ALPACA_API_KEY":"x","ALPACA_API_SECRET":"x"}),patch('trendlabs.alpaca_daily.requests.get',return_value=Mock(status_code=403)) as get:
            with self.assertRaisesRegex(RuntimeError,'HTTP 403'): fetch_daily('QQQ','2020-01-01','2020-01-03')
            get.assert_called_once()
    def test_next_open_cost_comparison(self):
        rng=np.random.default_rng(42)
        close=100*np.exp(np.cumsum(rng.normal(0,.01,140)))
        bars=pd.DataFrame({'ts':pd.date_range('2020-01-01',periods=140,tz='UTC').astype(str),'close':close,'open':close*.999})
        result=evaluate(bars,[],'QQQ')
        a=result['models']['price_only']['paper_cost_comparison']
        b=result['models']['price_plus_news']['paper_cost_comparison']
        self.assertEqual(a,b)
        self.assertEqual(a['blocks'],8)
        self.assertEqual(a['entry'],'next open')
        self.assertEqual(a['round_trip_cost_bps_approx'],20.)

if __name__=='__main__': unittest.main()
