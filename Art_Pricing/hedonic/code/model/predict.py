# -*- coding: utf-8 -*-
"""
入力作品の TV(将来価格)分布を出す
=================================
    python3 code/model/predict.py --artist "Yoshitomo Nara" --medium Painting --size-cm 100 \
        --house "Christie's" --place "Hong Kong" --horizon 5 [--buy-price 500000]

Medium: Print / Painting / Work on Paper / Sculpture / Other / Cardboard
価格はすべて USD・買い手手数料込みの落札価格(RP)ベース。
--buy-price なし: 「この属性の作品」の分布(作品固有の当たり外れ sigma_eps を含む)
--buy-price あり: その価格で買った作品の分布(固有プレミアムが率 rho で持続)+ 投資指標
"""
import os, sys, pickle, argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import h3                                         # noqa: E402
from fit import C_SERIES, C_MUTED, C_GRID, C_TEXT2   # noqa: E402


def load_model(path=None):
    """結果フォルダ(既定は results/ の最新)の model.pkl を読む。"""
    path = path or paths.model_path()
    if not os.path.exists(path):
        raise SystemExit(f"{path} が無い。先に python3 run_all.py を実行。")
    with open(path, "rb") as f:
        return pickle.load(f)


def plot_tv(res, title, path):
    t = res["table"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.fill_between(t["year"], t["p5"], t["p95"], color=C_SERIES, alpha=0.12, lw=0, label="5–95%")
    ax.fill_between(t["year"], t["p25"], t["p75"], color=C_SERIES, alpha=0.25, lw=0, label="25–75%")
    ax.plot(t["year"], t["median"], color=C_SERIES, lw=2, label="中央値")
    ax.plot(t["year"], t["mean"], color=C_SERIES, lw=2, ls="--", label="平均 (mean)")
    if res["buy_price"]:
        ax.axhline(res["buy_price"], color=C_TEXT2, lw=1, ls=":")
        ax.text(0, res["buy_price"], " 購入価格", fontsize=8, color=C_TEXT2, va="bottom")
    last = t.iloc[-1]
    ax.annotate(f"mean {last['mean']:,.0f}", (last["year"], last["mean"]), fontsize=8,
                color=C_TEXT2, xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("保有年数"); ax.set_ylabel("USD(落札価格ベース)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(color=C_GRID, lw=0.8); ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artist", required=True)
    ap.add_argument("--medium", default="Painting")
    ap.add_argument("--size-cm", type=float, required=True, help="最大辺 cm")
    ap.add_argument("--house", default="Christie's")
    ap.add_argument("--place", default="USA")
    ap.add_argument("--horizon", type=int, default=5, help="年")
    ap.add_argument("--buy-price", type=float, default=None, help="USD, 手数料込み")
    ap.add_argument("--sell-cost", type=float, default=None)
    ap.add_argument("--r", type=float, default=None, help="割引率(年)")
    ap.add_argument("--rho", type=float, default=None, help="作品固有プレミアムの持続率")
    ap.add_argument("--creation-year", type=float, default=None, help="制作年(不明なら省略)")
    ap.add_argument("--edition", type=float, default=None, help="エディション数(一点物・不明なら省略)")
    a = ap.parse_args()

    m = load_model()
    res = h3.value_work(m, a.artist, a.medium, a.size_cm, a.house, a.place, a.horizon,
                        a.buy_price, a.sell_cost, a.r, a.rho, a.creation_year, a.edition)
    u, d, p = res["used"], res["drift"], res["params"]
    print(f"[input] {a.artist} / {u['medium']} / {u['size_cm']:.0f}cm / {u['house']} / {u['place']}"
          f"  (未学習のハウス・開催地は Other 扱い)")
    print(f"[now]   公正価値 中央値 {res['fair_now_median']:,.0f} / 平均 {res['fair_now_mean']:,.0f} USD"
          f"   作品固有の sd {res['sigma_eps']:.2f}(log)")
    print(f"[drift] 年率 {d['growth_shrunk_y']:+.1%}(作家単独 {d['growth_raw_y']:+.1%} を市場平均へ縮小)")
    if a.buy_price:
        print(f"[buy]   {a.buy_price:,.0f} USD = 公正中央値の {np.exp(res['eps0']):.2f} 倍"
              f"(うち {p['rho']:.0%} が売却時まで持続と仮定)")
    print(f"[cost]  売却コスト {p['sell_cost']:.0%} / 割引率 {p['r']:.0%}\n")
    cols = ["year", "mean", "median", "p5", "p25", "p75", "p95", "net_mean_disc"]
    if a.buy_price:
        cols += ["P_beat_cost", "NPV_ratio", "IRR_median"]
    t = res["table"][cols]
    fmt = {c: (lambda v: f"{v:,.0f}") for c in cols[1:8]}
    fmt.update({c: (lambda v: f"{v:+.1%}" if pd.notna(v) else "") for c in ["NPV_ratio", "IRR_median"]})
    fmt["P_beat_cost"] = lambda v: f"{v:.0%}" if pd.notna(v) else ""
    print(t.to_string(index=False, formatters=fmt))

    P = paths.out("predictions")
    tag = f"{a.artist}_{u['medium']}_{a.size_cm:.0f}cm".replace(" ", "_")
    res["table"].to_csv(os.path.join(P, f"{tag}.csv"), index=False)
    title = (f"{a.artist} / {u['medium']} {a.size_cm:.0f}cm / {u['house']} {u['place']}  "
             f"TV 分布(USD)")
    plot_tv(res, title, os.path.join(P, f"{tag}.png"))
    print(f"\n[out] {P}/{tag}.csv / .png")


if __name__ == "__main__":
    main()
