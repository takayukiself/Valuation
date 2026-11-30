# -*- coding: utf-8 -*-
"""hedonic_est のバックテスト: est_model で h3 を差し替えて backtest.py を実行。
    backtest/lots.csv        エスティメートあり(出品中の作品)
    backtest/lots_noest.csv  同じモデルで予測時のみエスティメート欠損(在庫・未出品)
"""
import os, json
import pandas as pd
import est_model                                   # noqa: F401
import paths
import backtest

_orig = backtest.predict_lots
MASKED = []


def predict_lots(m, test, H, recent_median):
    r = _orig(m, test, H, recent_median)
    t = test.copy()
    t["log_est"] = 0.0; t["est_missing"] = 1.0       # エスティメートが無い作品として予測
    MASKED.append(_orig(m, t, H, recent_median))
    return r


backtest.predict_lots = predict_lots

if __name__ == "__main__":
    backtest.main()
    cfg = json.load(open(backtest.CONFIG, encoding="utf-8"))
    out = []
    for o, r in zip(cfg["origins"], MASKED):           # main と同じ順で起点を回す
        r = r.copy(); r.insert(0, "origin", str(pd.Period(o, freq="Q"))); out.append(r)
    lots = pd.concat(out, ignore_index=True)
    lots.to_csv(os.path.join(paths.out("backtest"), "lots_noest.csv"), index=False)
    s = backtest.summarize(lots)
    print(f"[backtest_est] エスティメートを隠した予測: {len(lots):,} 件 → {os.path.join(paths.out('backtest'), 'lots_noest.csv')}")
    print(s.round(3).to_string())
