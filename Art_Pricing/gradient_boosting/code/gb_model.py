# -*- coding: utf-8 -*-
"""
勾配ブースティング: 作品の属性(とエスティメート)から落札価格を学習し、hedonic と同じ答え合わせをする
====================================================================================================
    cd Art_Pricing && python3 run_all.py                            # 通常はこちら(この後に手法の比較・作品の予測)
    python3 gradient_boosting/code/gb_model.py                                         # 単独: results/ の最新フォルダに出力

モデル: scikit-learn の HistGradientBoostingRegressor(決定木を少しずつ足していく方法)。
    目的変数 = log(落札価格 USD、買い手手数料込み)。分位点の損失で 5%・25%・50%・75%・95% の 5 本を学習し、
    50% を予測の中心、5〜95% を 90% 範囲、25〜75% を 50% 範囲とする(分布の形を仮定しない)。
説明変数(2 通り):
    gb      作家・種別・ハウス・開催地(カテゴリ)、log サイズ、サイズ欠損、制作年、log エディション、売却時期、四半期
    gb_est  上に加えて log エスティメート中点、エスティメートの幅 log(上限/下限)、エスティメート欠損
売却時期について: 決定木は学習期間の外へ延ばせないので、将来の予測は「最後の時期の水準のまま」(成長なし)になる。
    hedonic のバックテストで作家ごとの伸びに予測力が無かったので、比較としてはむしろ公平。
答え合わせ: input/backtest_config.json(hedonic と共通)の同じ起点・年数・作家の条件(各起点までのデータだけで学習)。
    gb_est_noest  gb_est で学習したモデルに、予測する作品のエスティメートを隠して(欠損として)与える
                  (在庫や未出品の作品の評価はこの状況。エスティメート込みで学習した意味があるかの答え合わせ)
幅の補正: 分位点の損失で学習した範囲は狭すぎる(バックテストの 90% 的中率が 70〜80%)ので、
    1 年後までの答え合わせで 50%・90% の的中率がちょうどになる倍率を求め、作品の予測(predict_work.py)で使う。
出力: results/<日時>/backtest/lots_gb.csv・lots_gb_est.csv・lots_gb_est_noest.csv(1 件ごとの予測)、metrics_gb.csv、
      backtest/gb_calibration.csv(幅の補正の倍率)、
      model/gb_quantiles.pkl・gb_est_quantiles.pkl(全データで学習した 5 本のモデル)、
      model/importance.csv(説明変数の重要度)、figures/importance.png
"""
import os, sys, json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common", "code"))
import paths                                       # noqa: E402
import h3                                          # noqa: E402  (データの読み込みは hedonic と共通)
import fit                                         # noqa: E402  (フォント・色)

QS = [0.05, 0.25, 0.5, 0.75, 0.95]
CAT = ["artist", "medium", "house", "place"]
BASE = CAT + ["log_size", "size_missing", "creation_year", "log_edition", "t", "quarter"]
EST = ["log_est", "est_spread", "est_missing"]
VARIANTS = {"gb": BASE, "gb_est": BASE + EST}
NOEST = {"gb_est_noest": "gb_est"}                 # 予測時にエスティメートを隠す版(学習は gb_est)
PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=30, l2_regularization=1.0,
              categorical_features="from_dtype", early_stopping=False, random_state=0)


def features(df):
    d = pd.DataFrame(index=df.index)
    for c in CAT:
        d[c] = df[c].astype(str)
    d["log_size"] = np.log(df["size_cm"].astype(float))
    d["size_missing"] = df["size_missing"].astype(float)
    d["creation_year"] = pd.to_numeric(df.get("Creation_year"), errors="coerce")
    d["log_edition"] = np.where(df["edition_missing"] > 0, np.nan, df["log_edition"])
    d["t"] = df["date"].dt.year + (df["date"].dt.quarter - 1) / 4
    d["quarter"] = df["date"].dt.quarter.astype(float)
    lo, hi = df["Est_low"].astype(float), df["Est_high"].astype(float)
    ok = (lo > 0) & (hi > 0)
    d["log_est"] = np.where(ok, np.log(np.sqrt(lo * hi).where(ok, 1.0)), np.nan)
    d["est_spread"] = np.where(ok, np.log((hi / lo).where(ok, 1.0)), np.nan)
    d["est_missing"] = (~ok).astype(float)
    return d


def mask_est(X):
    """エスティメートが無い作品として扱う(学習データのエスティメート欠損の作品と同じ形)。"""
    X = X.copy()
    if "log_est" in X:
        X["log_est"] = np.nan; X["est_spread"] = np.nan; X["est_missing"] = 1.0
    return X


def as_cat(X, cats=None):
    """カテゴリ列を category 型に。学習時に無かった値は欠損(木は欠損用の枝で扱う)。"""
    X = X.copy(); cats = cats or {}
    for c in CAT:
        if c in X:
            X[c] = pd.Categorical(X[c], categories=cats.get(c, sorted(X[c].unique())))
    return X, {c: list(X[c].cat.categories) for c in CAT if c in X}


def fit_models(X, y):
    return {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **PARAMS).fit(X, y) for q in QS}


def predict(models, X):
    P = np.column_stack([models[q].predict(X) for q in QS])
    return np.sort(P, axis=1)                        # 分位点の逆転を防ぐ


def backtest(cfg, full, H):
    out = {v: [] for v in VARIANTS}
    for o in cfg["origins"]:
        origin = pd.Period(o, freq="Q"); end = origin.end_time
        train = h3.load_panel(verbose=False, until=end)
        arts = sorted(train["artist"].unique()) if cfg["artists"] == "all" else [a for a in train["artist"].unique() if a in cfg["artists"]]
        test = full[(full["date"] > end) & (full["date"] <= end + pd.DateOffset(years=H)) & full["artist"].isin(arts)].copy()
        test["hq"] = test["q"].map(lambda p: p.ordinal) - origin.ordinal
        test = test[(test["hq"] >= 1) & (test["hq"] <= 4 * H)]
        for v, cols in VARIANTS.items():
            Xtr, cats = as_cat(features(train)[cols])
            Xte, _ = as_cat(features(test)[cols], cats)
            models = fit_models(Xtr, train["y"].to_numpy())
            todo = [(v, Xte)] + [(nv, as_cat(mask_est(features(test)[cols]), cats)[0]) for nv, src in NOEST.items() if src == v]
            for vv, Xp in todo:
                out.setdefault(vv, []).append(_lots(origin, test, predict(models, Xp)))
                print(f"[gb] 起点 {origin} {vv}: 学習 {len(train):,} 件 / 答え合わせ {len(test):,} 件", flush=True)
    return {v: pd.concat(x, ignore_index=True) for v, x in out.items()}


def _lots(origin, test, P):
    r = pd.DataFrame({"origin": str(origin), "artist": test["artist"].to_numpy(), "date": test["date"].dt.date.to_numpy(),
                      "hq": test["hq"].to_numpy(), "y": test["y"].to_numpy(), "m": P[:, 2],
                      "q05": P[:, 0], "q25": P[:, 1], "q75": P[:, 3], "q95": P[:, 4]})
    r["hy"] = np.ceil(r["hq"] / 4).astype(int)
    return r


def _coverage_factor(g, lo, hi, target):
    """中央値からの距離を k 倍したとき的中率が target になる k(二分法)。"""
    y, m = g["y"].to_numpy(), g["m"].to_numpy()
    dl, du = m - g[lo].to_numpy(), g[hi].to_numpy() - m
    a, b = 0.5, 8.0
    for _ in range(40):
        k = (a + b) / 2
        cov = ((y >= m - k * dl) & (y <= m + k * du)).mean()
        a, b = (k, b) if cov < target else (a, k)
    return (a + b) / 2


def calibration(res):
    """1 年後までの答え合わせで、50%・90% 範囲の的中率がちょうどになる倍率(作品の予測で使う)。"""
    rows = []
    for v, lots in res.items():
        g = lots[lots["hy"] == 1]
        rows.append({"variant": v, "n": len(g), "k50": _coverage_factor(g, "q25", "q75", 0.5),
                     "k90": _coverage_factor(g, "q05", "q95", 0.9),
                     "cov50_raw": ((g["y"] >= g["q25"]) & (g["y"] <= g["q75"])).mean(),
                     "cov90_raw": ((g["y"] >= g["q05"]) & (g["y"] <= g["q95"])).mean()})
    return pd.DataFrame(rows).set_index("variant")


def summarize(g):
    e = g["y"] - g["m"]
    return pd.Series({"n": len(g), "bias": np.exp(e.mean()) - 1, "mae": e.abs().mean(),
                      "cov50": ((g["y"] >= g["q25"]) & (g["y"] <= g["q75"])).mean(),
                      "cov90": ((g["y"] >= g["q05"]) & (g["y"] <= g["q95"])).mean(),
                      "width90": np.exp((g["q95"] - g["q05"]).median()),
                      "r2": 1 - (e ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum()})


def importance(full, path_csv, path_png):
    """全データで学習した中央値のモデルの、説明変数の重要度(並べ替えたときの誤差の増え方)。"""
    rows = []
    t_end = full["date"].max().to_period("Q")
    for v, cols in VARIANTS.items():
        X, cats = as_cat(features(full)[cols])
        models = fit_models(X, full["y"].to_numpy()); mdl = models[0.5]
        pickle.dump({"models": models, "cats": cats, "cols": cols, "end_q": t_end,
                     "levels": {c: sorted(full[c].astype(str).unique()) for c in CAT}},
                    open(os.path.join(paths.out("model"), f"{v}_quantiles.pkl"), "wb"))
        smp = X.sample(min(8000, len(X)), random_state=0); ys = full["y"].loc[smp.index]
        pi = permutation_importance(mdl, smp, ys, n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
        rows += [{"variant": v, "feature": c, "importance": imp} for c, imp in zip(cols, pi.importances_mean)]
    t = pd.DataFrame(rows); t.to_csv(path_csv, index=False)
    names = {"artist": "作家", "medium": "種別", "house": "ハウス", "place": "開催地", "log_size": "サイズ", "size_missing": "サイズ欠損",
             "creation_year": "制作年", "log_edition": "エディション数", "t": "売却時期", "quarter": "四半期",
             "log_est": "エスティメート", "est_spread": "エスティメートの幅", "est_missing": "エスティメート欠損"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (v, g) in zip(axes, t.groupby("variant", sort=False)):
        g = g.sort_values("importance")
        ax.barh([names.get(f, f) for f in g["feature"]], g["importance"], color=fit.C_SERIES)
        ax.set_title({"gb": "属性だけ", "gb_est": "エスティメート込み"}[v], loc="left", fontsize=10)
        ax.set_xlabel("並べ替えたときの誤差(log)の増加"); ax.grid(axis="x", color=fit.C_GRID)
    fig.suptitle("勾配ブースティング: 説明変数の重要度", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(path_png, dpi=150); plt.close(fig)
    return t


def main():
    if not os.environ.get(paths.ENV):
        print(f"[gb] 結果フォルダ: {paths.new_run('gb_model.py 単独実行')}")
    cfg = json.load(open(os.path.join(paths.INPUT, "backtest_config.json"), encoding="utf-8"))
    H = int(cfg["horizon_years"]); h3.MIN_LOTS = int(cfg["min_lots"])
    full = h3.load_panel(verbose=False)
    imp = importance(full, os.path.join(paths.out("model"), "importance.csv"), os.path.join(paths.out("figures"), "importance.png"))
    print(imp.sort_values(["variant", "importance"], ascending=[True, False]).round(3).to_string(index=False))
    res = backtest(cfg, full, H)
    BT = paths.out("backtest"); rows = []
    for v, lots in res.items():
        lots.to_csv(os.path.join(BT, f"lots_{v}.csv"), index=False)
        rows.append(summarize(lots).rename(v))
    met = pd.DataFrame(rows); met.to_csv(os.path.join(BT, "metrics_gb.csv"))
    print(met.round(3).to_string())
    cal = calibration(res); cal.to_csv(os.path.join(BT, "gb_calibration.csv"))
    print("[gb] 幅の補正(1 年後までで的中率が 50%・90% になる倍率)\n" + cal.round(3).to_string())
    print(f"[out] {paths.run_dir()}")


if __name__ == "__main__":
    main()
