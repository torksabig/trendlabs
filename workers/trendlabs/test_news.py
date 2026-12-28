import unittest
from dataclasses import replace
from unittest.mock import patch
import pandas as pd
import numpy as np
from trendlabs.news import alpaca_events, sec_events, macro_events, news_features, dedupe, evaluate, fetch_alpaca, classify

def raw_news():
    return {"news":[{"id":1,"headline":"Company beats estimates","symbols":["QQQ"],"url":"https://example.com/1",
                     "created_at":"2020-01-01T10:00:00Z","updated_at":"2020-01-03T10:00:00Z"}]}

class NewsTests(unittest.TestCase):
    def test_revision_and_exact_boundary(self):
        bars=pd.DataFrame({"ts":["2020-01-02T20:00:00Z","2020-01-03T10:00:00Z","2020-01-03T20:00:00Z"]})
        e=alpaca_events(raw_news())
        self.assertEqual(news_features(bars,e,"QQQ").news_count.tolist(),[0,0,1])
        self.assertEqual(news_features(bars,e,"SPY").news_count.tolist(),[0,0,0])
    def test_dedup(self):
        e=alpaca_events(raw_news())[0]
        self.assertEqual(len(dedupe([e,e])),1)
        with self.assertRaises(ValueError):
            dedupe([e,replace(e,headline="changed")])
    def test_sec_uses_acceptance(self):
        p={"filings":{"recent":{"form":["8-K"],"acceptanceDateTime":["2020-01-03T16:30:00Z"],"accessionNumber":["1-2-3"],"primaryDocument":["x.htm"],"items":["2.02"]}}}
        e=sec_events(p,"AAPL","123")[0]
        self.assertEqual(e.available_at,"2020-01-03T16:30:00Z")
        self.assertIn("2.02",e.headline)
    def test_macro_vintage(self):
        p={"observations":[{"date":"2019-12-01","value":"1","realtime_start":"2020-01-01","realtime_end":"2020-01-31"}]}
        e=macro_events(p,"CPI","2020-01-02")[0]
        self.assertEqual(e.available_at,"2020-01-03T00:00:00+00:00")
    def test_mock_auth_and_pagination(self):
        with patch.dict("os.environ",{"ALPACA_API_KEY":"fixture","ALPACA_API_SECRET":"fixture"}), patch("trendlabs.news.get_json",return_value=raw_news()) as g:
            self.assertEqual(len(fetch_alpaca(["QQQ"],"2020-01-01","2020-01-04")),1)
            self.assertEqual(g.call_args.kwargs["params"]["include_content"],"false")
    def test_llm_fallback(self):
        class Mock:
            def chat_json(self,*args,**kwargs): return {"sentiment":20}
        e=alpaca_events(raw_news())[0]
        self.assertEqual(classify(e,Mock()).classification,"rules")
        class Good:
            def chat_json(self,*args,**kwargs):
                return {"sentiment":.2,"importance":.3,"relevance":.4,"horizon":"hours"}
        self.assertEqual(classify(e,Good()).classification,"llm")
    def test_future_event_cannot_change_past(self):
        times=pd.date_range("2020-01-01",periods=140,tz="UTC")
        bars=pd.DataFrame({"ts":times.astype(str),"close":100*np.exp(np.cumsum(np.random.default_rng(7).normal(0,.01,140)))})
        e=alpaca_events(raw_news())[0]
        future=replace(e, event_id="2",created_at="2020-05-01T00:00Z",updated_at="2020-05-01T00:00Z",available_at="2020-05-01T00:00Z")
        pd.testing.assert_frame_equal(news_features(bars.iloc[:100], [e], "QQQ"),news_features(bars.iloc[:100],[e,future],"QQQ"))
        r=evaluate(bars,[e,future],"QQQ")
        self.assertEqual(r["train_rows"],73)
        self.assertEqual(r["test_rows"],37)
        self.assertTrue(r["research_only"])

if __name__=="__main__": unittest.main()
