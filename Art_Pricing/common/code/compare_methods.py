# -*- coding: utf-8 -*-
"""
手法の比較: hedonic / hedonic_est / gradient_boosting の最新のバックテスト結果を、同じ答え合わせの作品で並べる
==========================================================================================================
    Art_Pricing/run_all.py で全手法の後に実行される(結果は common/results/<日時>/comparison/)。
    単独: python3 common/code/compare_methods.py(common/results/ の最新フォルダに出力)

読むもの(各手法の results/ の最新フォルダ):
    hedonic/.../backtest/lots.csv        予測の中心 m と sd s(正規分布)から 50%・90% 範囲を作る
    hedonic_est/.../backtest/lots.csv    同上(エスティメート込み)
    hedonic_est/.../backtest/lots_noest.csv   エスティメート込みで学習し、予測する作品にはエスティメートを与えない
    gradient_boosting/.../backtest/lots_gb.csv・lots_gb_est.csv・lots_gb_est_noest.csv   分位点 q05〜q95 を直接持つ
比べる指標: 誤差(log の平均絶対誤差)、偏り、50%・90% 範囲の的中率、90% 範囲の幅、学習外の R²。
    全手法に共通する作品(起点・作家・日付・価格が一致)だけで比べる。
注意: エスティメートを使う手法は、出品前に分かる情報を使った予測(出品中の作品の評価)。在庫の評価や長期の予測には使えない。
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                       # noqa: E402
import fit                                         # noqa: E402  (フォント・色)

METHODS = [  # (名前, 手法フォルダ, ファイル, 説明, 予測する作品にエスティメートを与えるか)
    ("ヘドニック", "hedonic", "lots.csv", "今のモデル(属性 + 作家ごとの相場の流れ)", False),
    ("ヘドニック + エスティメート", "hedonic_est", "lots.csv", "上にエスティメートを説明変数として追加", True),
    ("ヘドニック + エスティメート(予測時は無し)", "hedonic_est", "lots_noest.csv",
     "エスティメート込みで学習し、予測する作品にはエスティメートを与えない", False),
    ("勾配ブースティング", "gradient_boosting", "lots_gb.csv", "属性から機械学習(成長なし)", False),
    ("勾配ブースティング + エスティメート", "gradient_boosting", "lots_gb_est.csv", "上にエスティメートを追加", True),
    ("勾配ブースティング + エスティメート(予測時は無し)", "gradient_boosting", "lots_gb_est_noest.csv",
     "エスティメート込みで学習し、予測する作品にはエスティメートを与えない", False),
]
COLORS = [fit.C_SERIES, "#7a5bbf", "#b39ddb", "#c98a1b", "#c0443a", "#e8a59f"]


def load(folder, file):
    run = paths.latest_run_of(folder)
    p = os.path.join(run, "backtest", file) if run else None
    if not p or not os.path.exists(p):
        return None, run
    d = pd.read_csv(p)
    if "q05" not in d:                               # 正規分布の m, s から分位点を作る
        for q in [0.05, 0.25, 0.75, 0.95]:
            d[f"q{int(q * 100):02d}"] = d["m"] + stats.norm.ppf(q) * d["s"]
    d["key"] = d["origin"].astype(str) + "|" + d["artist"] + "|" + d["date"].astype(str) + "|" + d["y"].round(6).astype(str)
    d["key"] = d["key"] + "|" + d.groupby("key").cumcount().astype(str)
    return d[["key", "origin", "hy", "y", "m", "q05", "q25", "q75", "q95"]], run


def summarize(g):
    e = g["y"] - g["m"]
    return pd.Series({"件数": len(g), "誤差": e.abs().mean(), "偏り": np.exp(e.mean()) - 1,
                      "50% 的中率": ((g["y"] >= g["q25"]) & (g["y"] <= g["q75"])).mean(),
                      "90% 的中率": ((g["y"] >= g["q05"]) & (g["y"] <= g["q95"])).mean(),
                      "90% 範囲の幅(倍)": np.exp((g["q95"] - g["q05"]).median()),
                      "R²": 1 - (e ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum()})


def plot(res, by_h, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    names = list(res.index)
    for ax, col, title in [(axes[0], "誤差", "① 誤差(log、小さいほど良い)"), (axes[1], "90% 的中率", "② 90% 範囲の的中率(90% が理想)")]:
        cols_ = [COLORS[[m[0] for m in METHODS].index(n)] for n in names]
        ax.barh([n.replace("(", "\n(") for n in names[::-1]], res[col][::-1], color=cols_[::-1])
        for i, v in enumerate(res[col][::-1]):
            ax.text(v, i, f" {v:.2f}" if col == "誤差" else f" {v:.0%}", va="center", fontsize=8)
        ax.set_title(title, loc="left", fontsize=10); ax.grid(axis="x", color=fit.C_GRID)
    axes[1].axvline(0.9, color=fit.C_TEXT2, lw=1, ls=":"); axes[1].set_yticklabels([])
    for n in names:
        g = by_h[by_h["手法"] == n]
        axes[2].plot(g["hy"], g["誤差"], marker="o", color=COLORS[[m[0] for m in METHODS].index(n)], label=n,
                     ls="--" if "予測時は無し" in n else "-")
    axes[2].set_title("③ 何年後の予測か別の誤差", loc="left", fontsize=10); axes[2].set_xlabel("年後")
    axes[2].grid(color=fit.C_GRID)
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False)   # 線に重ならないよう図の下に置く
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(path, dpi=150); plt.close(fig)


def build_pdf(res, by_h, runs, fig_path, path):
    from build_report import P, table, figure, discussion, bullets, on_page, SimpleDocTemplate, A4, mm, KeepTogether
    story = []; A = story.append
    A(P("手法の比較(バックテスト)", "title"))
    A(P(f"同じ起点・同じ答え合わせの作品 {int(res['件数'].iloc[0]):,} 件で、{len(res)} 通りの予測方法を比べた。作成 {pd.Timestamp.today().date()}", "sub"))
    rows = [["手法", "中身", "結果フォルダ"]]
    for (n, folder, f, desc, _), _r in zip(METHODS, METHODS):
        if n in res.index:
            rows.append([n, desc, f"{folder}/results/{os.path.basename(runs[n])}"])
    A(table(rows, [0.32, 0.40, 0.28]))
    rows = [["手法", "誤差", "偏り", "50% 的中率", "90% 的中率", "90% 範囲の幅", "R²"]]
    for n, r in res.iterrows():
        rows.append([n, f"{r['誤差']:.2f}", f"{r['偏り']:+.0%}", f"{r['50% 的中率']:.0%}", f"{r['90% 的中率']:.0%}",
                     f"{r['90% 範囲の幅(倍)']:.0f} 倍", f"{r['R²']:.2f}"])
    A(table(rows, [0.40, 0.09, 0.09, 0.11, 0.11, 0.11, 0.09], align_right=tuple(range(1, 7))))
    A(P("誤差 = 予測と実際の log 価格の差の平均(0.5 なら典型的に約 1.6 倍ずれる)。偏りがマイナス = 予測が高すぎ。"
        "的中率は 50%・90% に近いほど範囲の幅が正しい。90% 範囲の幅 = 上限 ÷ 下限の中央値(狭いほど役に立つ)。", "cap"))
    A(figure(fig_path, "図 1 手法ごとの誤差・90% 範囲の的中率・何年後の予測か別の誤差。"))
    # 考察(自動)
    best = res["誤差"].idxmin(); base = res.loc["ヘドニック"] if "ヘドニック" in res.index else None
    items = [f"<b>誤差が最も小さいのは {best}</b>(誤差 {res.loc[best, '誤差']:.2f}、90% 範囲の幅 {res.loc[best, '90% 範囲の幅(倍)']:.0f} 倍)。"]
    if base is not None:
        for n, r in res.iterrows():
            if n == "ヘドニック":
                continue
            items.append(f"{n}: 誤差はヘドニックの {r['誤差'] / base['誤差']:.0%}、90% 範囲の幅は {r['90% 範囲の幅(倍)']:.0f} 倍"
                         f"(ヘドニック {base['90% 範囲の幅(倍)']:.0f} 倍)、90% 的中率 {r['90% 的中率']:.0%}。")
    est = [n for n, *_, e in METHODS if e and n in res.index]
    for base_n, est_n in [("ヘドニック", "ヘドニック + エスティメート(予測時は無し)"),
                          ("勾配ブースティング", "勾配ブースティング + エスティメート(予測時は無し)")]:
        if base_n in res.index and est_n in res.index:
            b_, e_ = res.loc[base_n], res.loc[est_n]
            better = e_["誤差"] < b_["誤差"] - 0.01
            items.append(f"<b>エスティメート込みで学習しても、予測時に無いと</b>({est_n}): 誤差 {e_['誤差']:.2f}"
                         f"(エスティメートを使わない {base_n} は {b_['誤差']:.2f})、偏り {e_['偏り']:+.0%}、90% 的中率 {e_['90% 的中率']:.0%}。"
                         + ("学習に入れたことで、エスティメートの無い作品の予測も良くなっている。" if better else
                            "エスティメートの無い作品の予測は良くならない。在庫・未出品の作品には、エスティメートを使わないモデルで十分。"))
    if est:
        items.append("<b>エスティメートの効果</b>: エスティメートには、オークションハウスが実物を見て判断した作品の出来・状態・来歴が入っている。"
                     "ただし出品前の作品にしか無いので、使えるのは『出品中の作品をいくらまでで買うか』(仕入れ判断)の場面に限られる。"
                     "在庫の評価・数年後の価格の見通しには、エスティメートを使わない手法を使う。")
    items.append("<b>勾配ブースティングの性質</b>: 学習した期間の外へ相場を延ばせないので、将来は『今の水準のまま』の予測になる。"
                 "一方、属性どうしの組み合わせ(大きい絵画は特に高い、など)を自動で拾える。")
    A(discussion(items, "考察(結果から自動生成)"))
    rows = [["手法", "年後", "件数", "誤差", "偏り", "90% 的中率"]]
    for _, r in by_h.iterrows():
        rows.append([r["手法"], f"{int(r.hy)}", f"{int(r['件数']):,}", f"{r['誤差']:.2f}", f"{r['偏り']:+.0%}", f"{r['90% 的中率']:.0%}"])
    A(KeepTogether([P("付表 何年後の予測か別", "h2"), table(rows, [0.38, 0.08, 0.12, 0.12, 0.14, 0.16], align_right=(1, 2, 3, 4, 5))]))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=16 * mm,
                            title="手法の比較", author="Art_Pricing")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)


def main():
    data, runs = {}, {}
    for n, folder, f, *_ in METHODS:
        d, run = load(folder, f)
        if d is not None:
            data[n], runs[n] = d, run
        else:
            print(f"[compare] {n}: 結果が無いので省略({folder}/results の最新に backtest/{f} が無い)")
    if len(data) < 2:
        print("[compare] 比べる手法が 2 つ未満なので省略"); return
    common = set.intersection(*(set(d["key"]) for d in data.values()))
    res, by_h = {}, []
    for n, d in data.items():
        d = d[d["key"].isin(common)]
        res[n] = summarize(d)
        for h, g in d.groupby("hy"):
            by_h.append({"手法": n, "hy": h, **summarize(g).to_dict()})
    res = pd.DataFrame(res).T; by_h = pd.DataFrame(by_h)
    out = paths.out("comparison")
    res.to_csv(os.path.join(out, "metrics.csv")); by_h.to_csv(os.path.join(out, "metrics_by_horizon.csv"), index=False)
    fig_path = os.path.join(out, "comparison.png"); plot(res, by_h, fig_path)
    build_pdf(res, by_h, runs, fig_path, os.path.join(out, "手法の比較.pdf"))
    with pd.option_context("display.width", 200):
        print(res.round(3).to_string())
    print(f"[out] {out}/(共通の作品 {len(common):,} 件)")


if __name__ == "__main__":
    main()
