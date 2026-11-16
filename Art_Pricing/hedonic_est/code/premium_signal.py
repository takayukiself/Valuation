# -*- coding: utf-8 -*-
"""
エスティメートに対する上振れ(相場の勢い)で、作家ごとの相場の伸びを予測できるかの答え合わせ
==========================================================================================
    cd Art_Pricing && python3 run_all.py                       # 通常はこちら
    python3 hedonic_est/code/premium_signal.py                             # 単独: results/ の最新フォルダに出力

考え方: オークションハウスはエスティメートを数か月前の相場で決める。相場が熱くなると落札がエスティメートを上回り、
    冷えると下回る。この「上振れ」が、その後の作家の相場の伸びを先取りしているなら、伸びの予測に使える。
作るもの(作家 × 年):
    上振れ        その年の落札の median( log(ハンマー価格) - log(エスティメート中点) )(エスティメートがある落札、5 件以上)
    上振れの変化  上振れ - その作家の過去 5 年の上振れ(作家ごとのエスティメートの付け方の癖を除く。過去 20 件以上)
    勢い          相場の指数の前年からの伸び(比べるための別の指標)
    伸び(答え)  その後 1 年・3 年の相場の指数の伸び。指数 = hedonic の最新モデルの作家 × 四半期の価格指数
                  (季節を除いた alpha の年平均、精度の重み付き)
検証:
    1. 全期間の回帰  伸び = a + b × 指標(誤差は年ごとのまとまりを考慮)。年の固定効果ありも(= 市場全体の動きを除き、
                     作家どうしの相対的な伸びを当てられるか)
    2. 学習外の予測  各年について、その年までに答えが出ているデータだけで回帰して翌年以降の伸びを予測し、
                     「伸びゼロ」「過去の平均の伸び」と誤差を比べる(= 実際に使った場合の答え合わせ)
    3. 順位の当たり  各年、指標の順位と実際の伸びの順位の相関(スピアマン)の平均
出力: results/<日時>/premium/ に panel.csv、regression.csv、oos.csv、premium.png、エスティメート上振れの検証.pdf
注意: 指数は全期間のデータで推定した値なので、答え側にはわずかに後から分かった情報が入る(指標側には入らない)。
"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "code"))
import paths                                       # noqa: E402
import h3                                          # noqa: E402
import fit                                         # noqa: E402

MIN_YEAR_LOTS, MIN_BASE_LOTS, BASE_Y = 5, 20, 5
HORIZONS = [1, 3]
OOS_START = 2008
SIGNALS = {"heat": "上振れの変化", "prem": "上振れ", "mom": "勢い(前年の伸び)"}


def premium_panel(full):
    d = full.copy()
    lo, hi = d["Est_low"].astype(float), d["Est_high"].astype(float)
    hp = d["rp_usd"] * d["HP"].astype(float) / d["RP"].astype(float)
    ok = (lo > 0) & (hi > 0) & (hp > 0)
    d = d[ok].assign(pr=np.log(hp[ok]) - 0.5 * (np.log(lo[ok]) + np.log(hi[ok])), year=d.loc[ok, "date"].dt.year)
    g = d.groupby(["artist", "year"])["pr"]
    P = pd.DataFrame({"prem": g.median(), "n_est": g.size()}).reset_index()
    rows = []
    for a, x in d.groupby("artist"):
        for y in P.loc[P["artist"] == a, "year"]:
            base = x[(x["year"] >= y - BASE_Y) & (x["year"] < y)]["pr"]
            rows.append({"artist": a, "year": y, "base": base.median() if len(base) >= MIN_BASE_LOTS else np.nan})
    P = P.merge(pd.DataFrame(rows), on=["artist", "year"])
    P.loc[P["n_est"] < MIN_YEAR_LOTS, "prem"] = np.nan
    P["heat"] = P["prem"] - P["base"]
    return P


def index_panel(m):
    """hedonic の作家 × 四半期の alpha を季節調整して年平均(精度の重み)。"""
    hed, seas = m["hed"], np.asarray(m["seasonal"])
    al, av = hed["alpha"], hed["alpha_var"]
    d = pd.DataFrame({"artist": al.index.get_level_values(0), "q": al.index.get_level_values(1),
                      "a": al.to_numpy(), "v": av.to_numpy()})
    d["a"] = d["a"] - seas[d["q"].map(lambda p: p.quarter).to_numpy() - 1]
    d["year"] = d["q"].map(lambda p: p.year); d["w"] = 1 / d["v"]
    g = d.assign(aw=d["a"] * d["w"]).groupby(["artist", "year"])
    I = (g["aw"].sum() / g["w"].sum()).rename("idx").reset_index()
    return I


def build(full, m):
    P = premium_panel(full)
    I = index_panel(m).set_index(["artist", "year"])["idx"]
    D = P.set_index(["artist", "year"])
    idx = lambda k: pd.Series([I.get((a, y + k), np.nan) for a, y in D.index], index=D.index)
    D["idx"] = idx(0); D["mom"] = D["idx"] - idx(-1)
    for h in HORIZONS:
        D[f"fwd{h}"] = (idx(h) - D["idx"]) / h            # 年率(log)
    return D.reset_index()


def ols_cluster(y, X, cl):
    X = np.column_stack([np.ones(len(y)), X]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; XtXi = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[cl == c].T @ e[cl == c], X[cl == c].T @ e[cl == c]) for c in np.unique(cl))
    G = len(np.unique(cl)); n, k = X.shape
    V = XtXi @ meat @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return b, np.sqrt(np.diag(V)), 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()


def regressions(D):
    rows = []
    for h in HORIZONS:
        for sig in SIGNALS:
            x = D.dropna(subset=[sig, f"fwd{h}"])
            for fe in (False, True):
                y, X = x[f"fwd{h}"].to_numpy(), x[sig].to_numpy()
                if fe:                                    # 年の固定効果 = 年ごとに平均を引く
                    y = y - x.groupby("year")[f"fwd{h}"].transform("mean").to_numpy()
                    X = X - x.groupby("year")[sig].transform("mean").to_numpy()
                b, se, r2 = ols_cluster(y, X, x["year"].to_numpy())
                rows.append({"年後": h, "指標": SIGNALS[sig], "年の固定効果": "あり" if fe else "なし", "件数": len(x),
                             "係数": b[1], "SE": se[1], "t": b[1] / se[1], "p": 2 * stats.t.sf(abs(b[1] / se[1]), x["year"].nunique() - 1),
                             "R²": r2})
    return pd.DataFrame(rows)


def oos(D):
    """各年 Y について、Y 時点で答えが出ているデータ(year + h <= Y)だけで回帰し、Y の伸びを予測。"""
    rows, rank = [], []
    for h in HORIZONS:
        f = f"fwd{h}"
        for Y in sorted(D["year"].unique()):
            if Y < OOS_START:
                continue
            te = D[(D["year"] == Y) & D[f].notna()]
            tr = D[(D["year"] + h <= Y) & D[f].notna()]
            if len(te) < 3 or len(tr) < 30:
                continue
            for sig in SIGNALS:
                a = tr.dropna(subset=[sig]); t = te.dropna(subset=[sig])
                if len(t) < 3:
                    continue
                b = np.polyfit(a[sig], a[f], 1)
                pred = np.polyval(b, t[sig])
                rows += [{"年後": h, "year": Y, "artist": r.artist, "指標": SIGNALS[sig], "y": r[f], "pred": p,
                          "zero": 0.0, "mean": a[f].mean()} for (_, r), p in zip(t.iterrows(), pred)]
                if len(t) >= 5:
                    rank.append({"年後": h, "year": Y, "指標": SIGNALS[sig], "rho": stats.spearmanr(t[sig], t[f])[0]})
    O = pd.DataFrame(rows); R = pd.DataFrame(rank)
    S = O.groupby(["年後", "指標"]).apply(lambda g: pd.Series({
        "件数": len(g), "誤差(指標)": (g["y"] - g["pred"]).abs().mean(), "誤差(伸びゼロ)": g["y"].abs().mean(),
        "誤差(過去の平均)": (g["y"] - g["mean"]).abs().mean(),
        "向きの的中": (np.sign(g["pred"] - g["mean"]) == np.sign(g["y"] - g["mean"])).mean()})).reset_index()
    S = S.merge(R.groupby(["年後", "指標"])["rho"].agg(["mean", "count"]).rename(columns={"mean": "順位相関", "count": "年数"}).reset_index(),
                on=["年後", "指標"], how="left")
    S["改善(過去の平均比)"] = 1 - S["誤差(指標)"] / S["誤差(過去の平均)"]
    return O, S, R


def plot(D, S, R, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    x = D.dropna(subset=["heat", "fwd3"])
    ax[0].scatter(x["heat"], x["fwd3"], s=9, color=fit.C_SERIES, alpha=0.45, lw=0)
    b = np.polyfit(x["heat"], x["fwd3"], 1); xs = np.linspace(x["heat"].quantile(0.01), x["heat"].quantile(0.99), 50)
    ax[0].plot(xs, np.polyval(b, xs), color="#c0443a", lw=2)
    ax[0].axhline(0, color=fit.C_TEXT2, lw=0.6); ax[0].axvline(0, color=fit.C_TEXT2, lw=0.6)
    ax[0].set_xlabel("上振れの変化(log、その年 − 過去 5 年)"); ax[0].set_ylabel("その後 3 年の伸び(log/年)")
    ax[0].set_title(f"① 上振れの変化とその後の伸び(傾き {b[0]:+.2f})", loc="left", fontsize=10); ax[0].grid(color=fit.C_GRID)
    s = S[S["年後"] == 3].set_index("指標")
    labs = list(SIGNALS.values()); v = [s.loc[l, "誤差(指標)"] if l in s.index else np.nan for l in labs]
    base = s["誤差(過去の平均)"].iloc[0]; zero = s["誤差(伸びゼロ)"].iloc[0]
    names = ["伸びゼロ", "過去の平均の伸び"] + labs; vals = [zero, base] + v
    cols = [fit.C_MUTED, fit.C_MUTED] + [fit.C_SERIES] * len(labs)
    ax[1].barh(names[::-1], vals[::-1], color=cols[::-1])
    for i, val in enumerate(vals[::-1]):
        ax[1].text(val, i, f" {val:.3f}", va="center", fontsize=8)
    ax[1].set_xlim(min(vals) * 0.9, max(vals) * 1.08)
    ax[1].set_title("② 3 年の伸びの学習外の誤差(小さいほど良い)", loc="left", fontsize=10); ax[1].grid(axis="x", color=fit.C_GRID)
    for sig, c in zip(SIGNALS.values(), [fit.C_SERIES, "#7a5bbf", "#c98a1b"]):
        r = R[(R["年後"] == 1) & (R["指標"] == sig)]
        ax[2].plot(r["year"], r["rho"], marker="o", ms=3, color=c, label=sig)
    ax[2].axhline(0, color=fit.C_TEXT2, lw=0.8)
    ax[2].set_title("③ 毎年の順位相関(指標 と 翌年の伸び)", loc="left", fontsize=10); ax[2].grid(color=fit.C_GRID)
    ax[2].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def build_pdf(D, reg, S, fig_path, run_h, path):
    from build_report import P, table, figure, discussion, on_page, SimpleDocTemplate, A4, mm, KeepTogether
    story = []; A = story.append
    A(P("エスティメートに対する上振れは相場の勢いを示すか", "title"))
    A(P(f"作家 {D['artist'].nunique()} 人 × 年 ・ 指数は hedonic/results/{os.path.basename(run_h)} ・ 作成 {pd.Timestamp.today().date()}", "sub"))
    A(P("オークションハウスはエスティメートを数か月前の相場で決める。相場が熱くなると落札がエスティメートを上回り、冷えると下回る。"
        "この上振れが作家の相場のその後の伸びを先取りしているなら、ヘドニックの伸びの予測(今は作家ごとの伸びに予測力が無い)を"
        "良くできる。ここでは、作家 × 年のデータで、上振れがその後 1 年・3 年の相場の伸びを当てるかを確かめた。", "body"))
    A(table([["指標", "作り方"],
             ["上振れ", "その年の落札の、ハンマー価格 ÷ エスティメート中点 の中央値(log)。エスティメートがある落札 5 件以上の年"],
             ["上振れの変化", "上振れ − その作家の過去 5 年の上振れ(作家ごとのエスティメートの付け方の癖を除く)"],
             ["勢い(前年の伸び)", "相場の指数の前年からの伸び(比べるための別の指標)"],
             ["伸び(答え)", "その後 h 年の相場の指数の伸び(log、年率)。指数は hedonic の作家 × 四半期の価格指数の年平均"]],
            [0.22, 0.78]))
    rows = [["年後", "指標", "年の固定効果", "件数", "係数", "t", "p", "R²"]]
    for _, r in reg.iterrows():
        rows.append([f"{r['年後']}", r["指標"], r["年の固定効果"], f"{int(r['件数'])}", f"{r['係数']:+.3f}", f"{r['t']:+.1f}",
                     f"{r['p']:.3f}", f"{r['R²']:.3f}"])
    A(KeepTogether([P("1. 全期間の回帰(伸び = a + b × 指標)", "h2"),
                    table(rows, [0.07, 0.22, 0.13, 0.09, 0.11, 0.09, 0.11, 0.10], align_right=(3, 4, 5, 6, 7)),
                    P("年の固定効果あり = 年ごとに作家の平均を引いた回帰(市場全体の上げ下げを除き、作家どうしの相対的な伸びを当てられるか)。"
                      "誤差は年ごとのまとまりを考慮(同じ年の作家は同じ市場の動きを受けるため)。", "cap")]))
    rows = [["年後", "指標", "件数", "誤差(指標)", "誤差(過去の平均)", "誤差(伸びゼロ)", "改善", "向きの的中", "順位相関"]]
    for _, r in S.iterrows():
        rows.append([f"{r['年後']}", r["指標"], f"{int(r['件数'])}", f"{r['誤差(指標)']:.3f}", f"{r['誤差(過去の平均)']:.3f}",
                     f"{r['誤差(伸びゼロ)']:.3f}", f"{r['改善(過去の平均比)']:+.1%}", f"{r['向きの的中']:.0%}", f"{r['順位相関']:+.2f}"])
    A(KeepTogether([P(f"2. 学習外の予測({OOS_START} 年以降、その年までに答えが出たデータだけで回帰)", "h2"),
                    table(rows, [0.06, 0.20, 0.07, 0.11, 0.13, 0.12, 0.09, 0.11, 0.11], align_right=tuple(range(2, 9))),
                    P("誤差 = 伸び(log/年)の平均絶対誤差。改善 = 過去の平均の伸びを使う場合と比べて誤差がどれだけ減ったか。"
                      "向きの的中 = 平均より伸びる/伸びないの向きが当たった割合(50% が当てずっぽう)。"
                      "順位相関 = 毎年の作家の順位の当たり具合の平均(0 = 無関係、1 = 完全)。", "cap")]))
    A(figure(fig_path, "図 1 ① 上振れの変化とその後 3 年の伸び(1 点 = 作家 × 年)。② 3 年の伸びの学習外の誤差。③ 毎年の順位相関。"))
    # 考察
    items = []
    for h in HORIZONS:
        s = S[(S["年後"] == h)].set_index("指標")
        if SIGNALS["heat"] not in s.index:
            continue
        r = s.loc[SIGNALS["heat"]]
        rg = reg[(reg["年後"] == h) & (reg["指標"] == SIGNALS["heat"]) & (reg["年の固定効果"] == "あり")].iloc[0]
        rg0 = reg[(reg["年後"] == h) & (reg["指標"] == SIGNALS["heat"]) & (reg["年の固定効果"] == "なし")].iloc[0]
        sig = rg["p"] < 0.05
        good = r["改善(過去の平均比)"] > 0.02
        items.append(f"<b>{h} 年後</b>: 上振れの変化の係数は {rg0['係数']:+.2f}(p {rg0['p']:.2f})、年の固定効果ありで {rg['係数']:+.2f}(p {rg['p']:.2f})。"
                     f"学習外では誤差 {r['誤差(指標)']:.3f}(過去の平均 {r['誤差(過去の平均)']:.3f}、改善 {r['改善(過去の平均比)']:+.1%})、"
                     f"向きの的中 {r['向きの的中']:.0%}、順位相関 {r['順位相関']:+.2f}。"
                     + ("上振れはその後の伸びを先取りしており、予測に使える。" if sig and good else
                        "統計的には関係が見えるが、予測の誤差はほとんど減らない。" if sig else
                        "その後の伸びを当てる力は見えない。" if not good else "誤差はやや減るが、統計的にははっきりしない。"))
    best = S[S["年後"] == 1].sort_values("誤差(指標)").iloc[0]
    items.append(f"1 年後で誤差が最も小さい指標は「{best['指標']}」(改善 {best['改善(過去の平均比)']:+.1%})。")
    beat0 = S[S["誤差(指標)"] < S["誤差(伸びゼロ)"]]
    items.append("どの指標も「伸びゼロ」(今の水準のまま)の予測より誤差が小さくならなかった。作家ごとの伸びは、"
                 "エスティメートの上振れを使っても当てられない(ヘドニックのバックテストと同じ結論)。" if beat0.empty else
                 "「伸びゼロ」より誤差が小さくなったのは " + "、".join(f"{r['年後']} 年後の{r['指標']}" for _, r in beat0.iterrows()) + "。")
    items.append("係数がマイナスなら「上振れした年の後は伸びが鈍る」(行き過ぎの戻り)を意味する。"
                 "エスティメートは相場に遅れて付くので、上振れは過去の上昇の結果でもあり、勢い(前年の伸び)と似た情報になりやすい。")
    A(discussion(items, "考察(結果から自動生成)"))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=16 * mm,
                            title="エスティメート上振れの検証", author="Art_Pricing")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def main():
    if not os.environ.get(paths.ENV):
        print(f"[premium] 結果フォルダ: {paths.run_dir()}(最新の結果フォルダに出力)")
    run_h = paths.latest_run_of("hedonic")
    mp = os.path.join(run_h or "", "model", "model.pkl")
    if not os.path.exists(mp):
        raise SystemExit(f"{mp} が無い。先に Art_Pricing で python3 run_all.py hedonic を実行。")
    m = pickle.load(open(mp, "rb"))
    full = h3.load_panel(verbose=False)
    D = build(full, m)
    reg = regressions(D)
    O, S, R = oos(D)
    out = paths.out("premium")
    D.to_csv(os.path.join(out, "panel.csv"), index=False); reg.to_csv(os.path.join(out, "regression.csv"), index=False)
    O.to_csv(os.path.join(out, "oos.csv"), index=False); S.to_csv(os.path.join(out, "oos_summary.csv"), index=False)
    fig_path = os.path.join(out, "premium.png"); plot(D, S, R, fig_path)
    build_pdf(D, reg, S, fig_path, run_h, os.path.join(out, "エスティメート上振れの検証.pdf"))
    with pd.option_context("display.width", 200):
        print(reg.round(3).to_string(index=False)); print(S.round(3).to_string(index=False))
    print(f"[out] {out}/")


if __name__ == "__main__":
    main()
