# -*- coding: utf-8 -*-
"""
ギャラリーの格(Tier)と品質調整済み価格指数: 所属の推移を図に重ね、Tier ごとの価格水準の差を推定する
================================================================================================
    python3 run_all.py                      # 通常はこちら(推定の後に実行される)
    python3 code/analysis/gallery_tier.py        # 単独: results/ の最新フォルダのモデルを使う

入力:
    data/reference/gallery_history.csv  作家 × 所属開始年 × ギャラリー × Tier(extract_galleries.py が原本から作る)
    model/model.pkl                     作家 × 四半期の品質調整済み指数 alpha とその推定分散
状態の決め方: 各作家・各年の状態は、その年までに所属したギャラリーのうち最も上の Tier
    (Tier1 > Tier2 > リスト外)。最初の所属記録より前は「無所属」。所属の終了は記録が無いので続くとみなす。
推定: alpha_{a,q} = 作家の固定効果 + 四半期の固定効果(市場全体の動き・季節) + sum_k gamma_k 1[状態 = k] + 誤差
    基準 = 無所属。gamma_k = 同じ作家が状態 k の時期は、無所属の時期より価格水準が何 % 高いか(log)。
    重み = 1/(alpha の推定分散 + その中央値)、SE は作家クラスタ。
    仕様 B では作家ごとの直線トレンドも入れる(上り調子の作家ほど大手に移る、という逆の因果を一部取り除く)。
    alpha は作家 × 四半期の固定効果なので、Tier を作品単位のヘドニック回帰に直接入れることはできない
    (作家 × 時期の変数は alpha に吸収される)。そのため指数の段階で推定する。
出力: results/<日時>/gallery/
"""
import os, sys, pickle
import numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import fit                                        # noqa: E402  (draw_index と色・フォント設定)
from fit import C_SERIES, C_MUTED, C_GRID, C_TEXT2   # noqa: E402

HIST = os.path.join(paths.REF, "gallery_history.csv")
STATES = ["無所属", "リスト外", "Tier2", "Tier1"]           # 0 / 3 / 2 / 1 の順に格が上がる
TIER_NAME = {1: "Tier1", 2: "Tier2", 3: "リスト外"}
SHADE = {"無所属": None, "リスト外": "#ecebe6", "Tier2": "#fbe9d0", "Tier1": "#dcefe4"}
C_RED = "#d03b30"
WIN_Q = 8                                          # 移籍前後の伸びを見る期間(四半期)


def state_by_year(h, years):
    """各年の状態(その年までの最上位 Tier。記録より前は無所属)。"""
    out = {}
    for y in years:
        t = h.loc[h["year"] <= y, "tier"]
        out[y] = TIER_NAME[int(t.min())] if len(t) else "無所属"
    return out


def build_panel(m, hist):
    rows = []
    seas = np.asarray(m["seasonal"])
    for a, h in hist.groupby("artist"):
        if a not in m["trends"]:
            continue
        tr = m["trends"][a]; grid = tr["grid"]
        st = state_by_year(h, sorted(set(grid.year)))
        for q, al, av, sm_ in zip(grid, tr["alpha"], tr["alpha_var"], tr["disp"]["as"][:, 0]):
            rows.append({"artist": a, "q": q, "year": q.year, "alpha": al, "alpha_var": av,
                         "alpha_sa": al - seas[q.quarter - 1] if np.isfinite(al) else np.nan,
                         "smooth": sm_, "state": st[q.year]})
    return pd.DataFrame(rows)


def transitions(m, hist, panel):
    """状態が変わった時点(データの期間内)と、その前後 2 年の平滑指数の伸び(年率)。"""
    rows = []
    for a, g in panel.groupby("artist"):
        g = g.reset_index(drop=True)
        ch = g.index[g["state"] != g["state"].shift()][1:]
        for i in ch:
            y = g.loc[i, "year"]
            gal = hist[(hist["artist"] == a) & (hist["year"] == y)]
            pre = (g.loc[i, "smooth"] - g.loc[max(i - WIN_Q, 0), "smooth"]) / (min(i, WIN_Q) / 4) if i > 0 else np.nan
            j = min(i + WIN_Q, len(g) - 1)
            post = (g.loc[j, "smooth"] - g.loc[i, "smooth"]) / ((j - i) / 4) if j > i else np.nan
            rows.append({"artist": a, "year": y, "from": g.loc[i - 1, "state"], "to": g.loc[i, "state"],
                         "gallery": " / ".join(gal["gallery"]), "growth_pre_y": np.expm1(pre),
                         "growth_post_y": np.expm1(post), "post_years": (j - i) / 4})
    return pd.DataFrame(rows)


def estimate(panel, trend=False):
    d = panel[np.isfinite(panel["alpha"])].copy()
    X = pd.get_dummies(d["state"]).reindex(columns=STATES, fill_value=0).drop(columns="無所属").astype(float)
    fe = [pd.get_dummies(d["artist"], prefix="a", drop_first=True), pd.get_dummies(d["q"].astype(str), prefix="q", drop_first=True)]
    if trend:
        t = (d["q"].map(lambda p: p.ordinal) - d["q"].map(lambda p: p.ordinal).mean()) / 40.0
        fe.append(pd.get_dummies(d["artist"], prefix="tr").mul(t, axis=0))
    Z = sm.add_constant(pd.concat([X] + fe, axis=1).astype(float))
    Z = Z.loc[:, Z.std() > 0].assign(const=1.0)
    w = 1 / (d["alpha_var"] + d["alpha_var"].median())
    r = sm.WLS(d["alpha"], Z, weights=w).fit(cov_type="cluster", cov_kwds={"groups": d["artist"].factorize()[0]})
    out = []
    for k in STATES[1:]:
        if k not in r.params:
            continue
        n_art = d.groupby("artist")["state"].apply(lambda s: (s == k).any() and (s != k).any()).sum()
        out.append({"state": k, "beta": r.params[k], "se": r.bse[k], "p": r.pvalues[k],
                    "pct": np.expm1(r.params[k]), "lo": np.expm1(r.params[k] - 1.96 * r.bse[k]),
                    "hi": np.expm1(r.params[k] + 1.96 * r.bse[k]),
                    "n_artists_with_change": int(n_art), "n_obs_state": int((d["state"] == k).sum())})
    for k, base in [("Tier1", "リスト外"), ("Tier2", "リスト外"), ("Tier1", "Tier2")]:   # 無所属を通さない比較
        if k in r.params and base in r.params:
            tt = r.t_test(f"{k} - {base} = 0")
            b_, se_ = float(tt.effect[0]), float(tt.sd[0][0])
            out.append({"state": f"{k} − {base}", "beta": b_, "se": se_, "p": float(tt.pvalue),
                        "pct": np.expm1(b_), "lo": np.expm1(b_ - 1.96 * se_), "hi": np.expm1(b_ + 1.96 * se_),
                        "n_artists_with_change": None, "n_obs_state": None})
    return pd.DataFrame(out), int((d["state"] == "無所属").sum()), d["artist"].nunique()


# ---------------- 図 ----------------
def plot_artists(m, hist, panel, arts, path):
    nc = 3; nr = int(np.ceil(len(arts) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.3 * nc, 2.6 * nr), squeeze=False)
    for ax, a in zip(axes.flat, arts):
        fit.draw_index(ax, m, a)
        g = panel[panel["artist"] == a]
        t0, t1 = ax.get_xlim()
        for st, gg in g.groupby((g["state"] != g["state"].shift()).cumsum()):    # 状態の期間を薄く塗る
            s = gg["state"].iloc[0]
            if SHADE[s]:
                ax.axvspan(gg["q"].iloc[0].to_timestamp(), (gg["q"].iloc[-1] + 1).to_timestamp(), color=SHADE[s], lw=0, zorder=0)
        ax.set_xlim(t0, t1)
        tr = g.reset_index(drop=True)
        for k, i in enumerate(tr.index[tr["state"] != tr["state"].shift()][1:]):
            y = tr.loc[i, "year"]; x = pd.Timestamp(year=int(y), month=1, day=1)
            gal = hist[(hist["artist"] == a) & (hist["year"] == y)]["gallery"].iloc[0]
            ax.axvline(x, color=C_RED, lw=1.4, zorder=5)
            ax.text(x, 0.97 - 0.17 * (k % 2), f" {tr.loc[i, 'state']}\n {gal[:16]}", transform=ax.get_xaxis_transform(),
                    fontsize=6.3, color=C_RED, va="top")
        first = tr["state"].iloc[0]
        ax.set_title(f"{a}(最初: {first})", fontsize=8.5, loc="left"); ax.tick_params(labelsize=6.5)
    for ax in list(axes.flat)[len(arts):]:
        ax.axis("off")
    fig.suptitle("品質調整済み価格指数とギャラリー所属の推移  赤線: 状態が変わった年 / 背景: 灰 = リスト外、橙 = Tier2、緑 = Tier1、白 = 無所属",
                 x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_effects(res, path):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    y = np.arange(len(STATES) - 1)
    for k, (lab, r, c, off) in enumerate([("仕様 A: 作家・四半期の固定効果", res["A"], C_SERIES, 0.15),
                                           ("仕様 B: A + 作家ごとの直線トレンド", res["B"], C_MUTED, -0.15)]):
        r = r.set_index("state").reindex(STATES[1:])                 # 無所属との比較だけ描く
        ax.errorbar(r["pct"], y + off, xerr=[r["pct"] - r["lo"], r["hi"] - r["pct"]], fmt="o", color=c, ms=5,
                    elinewidth=1.6, capsize=2, label=lab)
    ax.axvline(0, color=C_TEXT2, lw=1)
    ax.set_yticks(y); ax.set_yticklabels(STATES[1:])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("無所属の時期と比べた価格水準(95% 区間)")
    ax.grid(axis="x", color=C_GRID); ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    if not os.path.exists(HIST):
        raise SystemExit(f"{HIST} が無い。python3 code/ingest/extract_galleries.py を先に実行。")
    m = pickle.load(open(paths.model_path(), "rb"))
    hist = pd.read_csv(HIST)
    out = paths.out("gallery")
    panel = build_panel(m, hist)
    tr = transitions(m, hist, panel)
    res = {}
    for k, trend in [("A", False), ("B", True)]:
        r, n_base, n_art = estimate(panel, trend)
        r.insert(0, "spec", k); res[k] = r
    eff = pd.concat(res.values())
    eff.to_csv(os.path.join(out, "gallery_effects.csv"), index=False)
    tr.to_csv(os.path.join(out, "gallery_transitions.csv"), index=False)
    panel.assign(q=panel["q"].astype(str)).to_csv(os.path.join(out, "gallery_states.csv"), index=False)
    arts = sorted(panel["artist"].unique(), key=lambda a: -m["hed"]["n_by_artist"][a])
    half = int(np.ceil(len(arts) / 2))
    plot_artists(m, hist, panel, arts[:half], os.path.join(out, "gallery_index_1.png"))
    plot_artists(m, hist, panel, arts[half:], os.path.join(out, "gallery_index_2.png"))
    plot_effects(res, os.path.join(out, "gallery_effects.png"))
    with pd.option_context("display.width", 200):
        print(eff.round(3).to_string(index=False))
        print(f"\n[gallery] 作家 {n_art} 人、無所属の観測 {n_base} 四半期")
        print(tr.round(3).to_string(index=False))
    excluded = sorted(set(m["trends"]) - set(panel["artist"]))
    if excluded:
        print(f"[gallery] 所属の記録が無く外した作家: {excluded}")
    print(f"[out] {out}/")


if __name__ == "__main__":
    main()
