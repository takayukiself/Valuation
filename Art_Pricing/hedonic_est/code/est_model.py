# -*- coding: utf-8 -*-
"""
hedonic_est: hedonic のモデル(code/model/h3.py を共有)に、オークションハウスのエスティメートを説明変数として足す
=========================================================================================================
足す列:
    log_est      log(エスティメートの中点(下限と上限の幾何平均, USD, ハンマー価格))
    est_missing  エスティメートが無い落札 = 1(log_est は 0 で埋める)
エスティメートは出品前に分かる専門家の評価で、作品の出来・状態・来歴の情報を含む。そのため
「出品中・出品予定の作品の評価(自社の仕入れ判断)」に使う手法で、在庫の評価や長期の予測には使えない
(エスティメート自体がその時点の相場を反映するので、価格指数 alpha は「エスティメートに対する上振れ」の意味に変わる)。
このモジュールを import すると h3 の読み込みと設計行列が差し替わる(fit.py・backtest.py はそのまま使う)。
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "code"))
import paths                                       # noqa: E402  (hedonic_est の paths。hedonic のコードも sys.path に入る)
import h3                                          # noqa: E402

EST_COLS = ["log_est", "est_missing"]
_orig_vintage = h3.add_vintage_edition
_OrigDesign = h3.Design


def add_vintage_edition(d):
    """制作年・エディションに加えてエスティメートの列を作る(load_panel と予測入力の両方から呼ばれる)。"""
    d = _orig_vintage(d)
    lo = d["Est_low"].astype(float) if "Est_low" in d else np.nan
    hi = d["Est_high"].astype(float) if "Est_high" in d else np.nan
    mid = np.sqrt(lo * hi) if "Est_low" in d and "Est_high" in d else None
    if mid is None:
        d["est_missing"] = 1.0; d["log_est"] = 0.0
        return d
    ok = (mid > 0) & np.isfinite(mid)
    d["est_missing"] = (~ok).astype(float)
    d["log_est"] = np.where(ok, np.log(mid.where(ok, 1.0)), 0.0)
    return d


class Design(_OrigDesign):
    def __init__(self, df):
        super().__init__(df)
        self.cols = self.cols + [c for c in EST_COLS if df[c].std() > 0]
        self.cols, self.dropped = self._drop_collinear(df)


h3.add_vintage_edition = add_vintage_edition
h3.Design = Design
h3.METHOD_NOTE = "hedonic_est(エスティメート込み)"
