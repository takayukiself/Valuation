# -*- coding: utf-8 -*-
"""
作家ごとの分析(per-artist)
===========================
data/ 内の作家別 CSV(Yoshitomo_Nara.csv と同スキーマ)を 1 本ずつ、
art_hedonic_ssm.py の状態空間ヘドニックにかける。

各作家について:
    log RP_i = mu_m + x_i'beta + eps_i            (落札分のみ)
    mu_m = 品質調整済み対数価格指数(Kalman local linear trend)
    x'beta = 時間不変ヘドニック premia

出力: 作家別の指数 CSV / 係数 / 要約表 / 全作家の指数を重ねた図。
"""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import art_hedonic_ssm as A          # 同じフォルダの core を読む

warnings.filterwarnings("ignore")
DATA_DIR = "data"
OUT_DIR  = "out_per_artist"
MIN_SOLD = 40                        # これ未満はヘドニック不安定なのでスキップ


def analyze_one(path):
    d, ref = A.load(path)
    if len(d) < MIN_SOLD:
        return None
    res = A.fit_hedonic(d)
    mu = res["mu"].dropna()
    yrs = (mu.index[-1] - mu.index[0]).days / 365.25
    total = float(mu.iloc[-1] - mu.iloc[0])
    cagr = np.exp(total / yrs) - 1 if yrs > 0 else np.nan
    # 上位 premia(絶対値)
    order = np.argsort(-np.abs(res["beta"]))[:6]
    top = "; ".join(f"{res['names'][i]}={res['beta'][i]:+.2f}" for i in order)
    idx100 = (np.exp(mu) / np.exp(mu.iloc[0]) * 100).rename("index100")
    return {"res": res, "mu": mu, "idx100": idx100,
            "row": {"n_sold": len(d), "months": mu.shape[0],
                    "adjR2": round(res["adjR2"], 3), "sigma_eps": round(res["sigma"], 3),
                    "trend": res["trend_spec"]["name"], "index_x": round(np.exp(total), 2),
                    "CAGR": round(cagr, 4), "top_premia": top}}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"{DATA_DIR}/ に CSV が無い。")
    print(f"[per-artist] {len(files)} files in {DATA_DIR}/")

    summary, curves = {}, {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            out = analyze_one(f)
        except Exception as e:
            print(f"  [skip] {name}: {e}"); continue
        if out is None:
            print(f"  [skip] {name}: 落札数 < {MIN_SOLD}"); continue
        summary[name] = out["row"]
        curves[name] = out["idx100"]
        out["mu"].rename("mu").to_csv(os.path.join(OUT_DIR, f"{name}_index.csv"))
        r = out["row"]
        print(f"  {name:<22} N={r['n_sold']:<5} adjR2={r['adjR2']:.2f} "
              f"sig={r['sigma_eps']:.2f} idx x{r['index_x']:<5} CAGR={r['CAGR']:+.1%} "
              f"[{r['trend']}]")

    # 要約表
    tab = pd.DataFrame(summary).T
    tab.index.name = "artist"
    tab.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print(f"\n[out] {OUT_DIR}/summary.csv  +  各作家 *_index.csv")

    # 全作家の指数を重ねる(基準=各系列の初月 100)
    if curves:
        fig, ax = plt.subplots(figsize=(13, 7))
        for name, s in sorted(curves.items()):
            ax.plot(s.index, s.values, lw=1.2, label=name)
        ax.set_yscale("log"); ax.set_ylabel("index (first month = 100)")
        ax.set_title("quality-adjusted price index by artist")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "indices_overlay.png"), dpi=130)
        print(f"[out] {OUT_DIR}/indices_overlay.png")

    # 対象作品の評価が要るなら作家単位では art_hedonic_ssm.py を直接:
    #   python3 art_hedonic_ssm.py --csv data/<Artist>.csv --medium キャンバス --size-cm 150


if __name__ == "__main__":
    main()
