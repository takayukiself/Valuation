# -*- coding: utf-8 -*-
"""
作家ごとの分析(per-artist)
===========================
data/ の作家別 CSV(ファイル名 = 「名前 空白 苗字.csv」想定)を 1 本ずつ、
art_hedonic_ssm.py の状態空間ヘドニックにかける。

- data/ にある全作家を必ず処理し、成功も失敗も summary.csv に 1 行ずつ残す。
- 各作家の図は 4 枚を別々の PNG で out_per_artist/<Artist>/ に保存:
    _1_index.png(価格指数) / _2_forecast.png(代表作の履歴・予測)
    _3_hedonic.png(ヘドニック係数) / _4_tv.png(割引後純TV)
- 通貨は core が USD へ換算し、構成と換算不能通貨をログ表示(監査可能)。
"""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import art_hedonic_ssm as A

warnings.filterwarnings("ignore")
DATA_DIR = "data"
OUT_DIR  = "out_per_artist"
MIN_SOLD = 30                       # これ未満は指数推定が不安定。行は残すが図は作らない


def _safe(name):
    return name.replace(" ", "_").replace("/", "_")


def _default_target(d, ref):
    """代表作 = 最頻 medium/house/place・中央サイズ(forecast/TV 図用の既定)。"""
    mode = lambda c: d[c].value_counts().idxmax()
    return {"medium": mode("medium"), "house": mode("house"), "place": mode("place"),
            "size_cm": float(d["size_cm"].median()), "_ref_size": ref}


def analyze_one(path):
    name = os.path.splitext(os.path.basename(path))[0]     # 「名前 空白 苗字」
    d, ref = A.load(path)
    row = {"artist": name, "n_sold": len(d)}
    if len(d) < MIN_SOLD:
        row["status"] = f"skip(<{MIN_SOLD} sold)"
        return name, row, None
    res = A.fit_hedonic(d)
    fc  = A.forecast_trend(res, A.HORIZON_M)
    tgt = _default_target(d, ref)
    xstar = A.target_vector(res, tgt)
    val = A.value_target(res, fc, xstar)

    sub = os.path.join(OUT_DIR, _safe(name)); os.makedirs(sub, exist_ok=True)
    A.make_plots(res, fc, val["tv"], xstar, tag=_safe(name), outdir=sub)      # 4 枚別 PNG
    res["mu"].rename("mu").to_csv(os.path.join(sub, f"{_safe(name)}_index.csv"))
    val["tv"].to_csv(os.path.join(sub, f"{_safe(name)}_target_tv.csv"), index=False)

    mu = res["mu"].dropna()
    yrs = (mu.index[-1] - mu.index[0]).days / 365.25
    total = float(mu.iloc[-1] - mu.iloc[0])
    order = np.argsort(-np.abs(res["beta"]))[:6]
    row.update({"status": "ok", "months": mu.shape[0],
                "adjR2": round(res["adjR2"], 3), "sigma_eps": round(res["sigma"], 3),
                "trend": res["trend_spec"]["name"], "index_x": round(np.exp(total), 2),
                "CAGR": round(np.exp(total / yrs) - 1, 4) if yrs > 0 else np.nan,
                "cur_exp_target": round(val["cur_exp"], 0),
                "top_premia": "; ".join(f"{res['names'][i]}={res['beta'][i]:+.2f}" for i in order)})
    return name, row, (np.exp(mu) / np.exp(mu.iloc[0]) * 100).rename(name)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
    if not files:
        raise SystemExit(f"{DATA_DIR}/ に CSV が無い。")
    print(f"[per-artist] {len(files)} files in {DATA_DIR}/\n")

    rows, curves = [], {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            nm, row, curve = analyze_one(f)
        except Exception as e:                       # 失敗しても行を残す(全作家を返す)
            rows.append({"artist": name, "status": f"error: {type(e).__name__}: {e}"})
            print(f"  {name:<24} ERROR: {e}")
            continue
        rows.append(row)
        if curve is not None:
            curves[nm] = curve
        if row["status"] == "ok":
            print(f"  {name:<24} N={row['n_sold']:<5} adjR2={row['adjR2']:.2f} "
                  f"sig={row['sigma_eps']:.2f} idx x{row['index_x']:<6} "
                  f"CAGR={row['CAGR']:+.1%} [{row['trend']}]")
        else:
            print(f"  {name:<24} {row['status']}  (N={row.get('n_sold','?')})")

    # 全作家(成功+失敗)を 1 表に
    tab = pd.DataFrame(rows).set_index("artist")
    tab.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print(f"\n[out] {OUT_DIR}/summary.csv  +  out_per_artist/<Artist>/ に各作家の 4 枚 PNG と CSV")

    # 全作家の指数を 1 枚に重ねる(参考)
    if curves:
        fig, ax = plt.subplots(figsize=(13, 7))
        for nm, s in sorted(curves.items()):
            ax.plot(s.index, s.values, lw=1.1, label=nm)
        ax.set_yscale("log"); ax.set_ylabel("index (first month = 100)")
        ax.set_title("quality-adjusted price index by artist")
        ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "indices_overlay.png"), dpi=130)
        plt.close(fig)
        print(f"[out] {OUT_DIR}/indices_overlay.png")


if __name__ == "__main__":
    main()
