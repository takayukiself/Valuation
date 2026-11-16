# -*- coding: utf-8 -*-
"""
モデルを推定し、結果フォルダ results/<日時>/ に保存する
======================================================
    python3 run_all.py          # 通常はこちら(推定から解説 PDF まで一括)
    python3 code/model/fit.py        # 推定だけ。単独で実行すると新しい結果フォルダを作る

model/model.pkl                 : 予測・提案書・レポートが読む推定済みモデル
tables/beta_common.csv          : 全作家共通の係数 beta, SE, 作家間 sd tau(マクロ)
tables/beta_by_artist.csv       : 作家別の縮小推定 beta+b_a(作家内データが MIN_COL_N 件未満の列は空欄)
tables/artist_summary.csv       : 作家別の件数・残差 sd・ドリフト(生/縮小)
tables/artist_index.csv         : 作家×四半期の品質調整済み指数(alpha と平滑値)
tables/seasonal.csv             : 全作家共通の四半期季節効果(log, 合計 0)
tables/buyer_premium.csv        : ハウス × 価格帯の買い手手数料 RP/HP(売却コストの推定に使う)
tables/rho_repeat_sales.csv     : リピートセールによる持続率 rho(仕様別)
tables/repeat_sales_pairs.csv   : rho の推定に使った同一作品の売却ペア(目視確認用)
figures/1_beta_common.png / 2_artist_index.png / 3_drift.png
figures/artists/<作家>.png      : 作家ごとの価格指数(2_artist_index.png の 1 作家分を大きく)
"""
import os, sys, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import h3                                         # noqa: E402

C_SERIES, C_MUTED, C_GRID, C_TEXT2 = "#2a78d6", "#a3a29c", "#e6e5e0", "#52514e"
plt.rcParams.update({"font.family": ["Hiragino Sans", "DejaVu Sans"], "axes.edgecolor": C_GRID,
                     "axes.labelcolor": C_TEXT2, "xtick.color": C_TEXT2, "ytick.color": C_TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})


def tables(m):
    hed, cols = m["hed"], m["hed"]["cols"]
    common = pd.DataFrame({"beta": hed["beta"], "se": hed["beta_se"], "tau_between_artist": hed["tau"],
                           "n_artists_informative": hed["informative"].sum().to_numpy()}, index=cols)
    common["multiplier"] = np.exp(common["beta"])
    by = pd.DataFrame(hed["beta_a"], index=cols).where(hed["informative"].T)

    summ = m["drift"].copy()
    summ.insert(0, "n_sold", hed["n_by_artist"].reindex(summ.index))
    summ.insert(1, "sigma_eps", hed["sigma_a"].reindex(summ.index))
    summ["n_quarters"] = [m["trends"][a]["n_q_obs"] for a in summ.index]
    summ["n_quarters_window"] = [m["trends"][a]["n_q_obs_window"] for a in summ.index]
    summ["trend_params_fixed"] = [m["trends"][a]["fc"]["fixed"] for a in summ.index]

    rows = []
    for a, tr in m["trends"].items():
        d = tr["disp"]
        rows.append(pd.DataFrame({"artist": a, "quarter": tr["grid"].astype(str),
                                  "alpha": tr["alpha"], "alpha_se": np.sqrt(tr["alpha_var"]),
                                  "smoothed": d["as"][:, 0], "smoothed_se": np.sqrt(d["Ps"][:, 0, 0]),
                                  "n_lots": None}))
    idx = pd.concat(rows, ignore_index=True)
    idx.loc[idx["alpha"].isna(), "alpha_se"] = np.nan
    return common, by, summ.sort_values("growth_shrunk_y", ascending=False), idx


def plot_beta(common, path):
    c = common.sort_values("beta")
    fig, ax = plt.subplots(figsize=(8, 0.26 * len(c) + 1.2))
    yy = np.arange(len(c))
    ax.barh(yy, 2 * c["tau_between_artist"], left=c["beta"] - c["tau_between_artist"],
            height=0.6, color=C_GRID, label="作家間のばらつき ±tau")
    ax.errorbar(c["beta"], yy, xerr=1.96 * c["se"], fmt="o", ms=4, color=C_SERIES,
                elinewidth=2, capsize=0, label="共通係数 beta (95%)")
    ax.axvline(0, color=C_MUTED, lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(c.index, fontsize=8)
    ax.set_xlabel("log points(基準: Print / Christie's / USA / 中央サイズ)")
    ax.set_title("全作家共通のヘドニック係数と作家間のばらつき", loc="left", fontsize=11)
    ax.grid(axis="x", color=C_GRID, lw=0.8); ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


INDEX_LEGEND = ("灰色の点と線: 四半期ごとの値(季節効果込み、予測部分も同じ) / 青の実線: 平滑値(季節調整済み) / "
                "青の破線と帯: {h}年予測の中央値(季節調整済み)と90%")


def draw_index(ax, m, a, horizon_y=5):
    """作家 a の品質調整済み価格指数(現在 = 100)を ax に描く。x 軸は最初のデータから予測の終わりまで。"""
    tr = m["trends"][a]; t = tr["grid"].to_timestamp()
    base = tr["disp"]["as"][-1, 0]                      # 現在 = 100
    al = np.asarray(tr["alpha"]); ok = np.isfinite(al)
    # 薄い灰色: 四半期の推定値(点)とそれをつないだ線 = 季節効果を含む実際の動き
    pos = np.flatnonzero(ok)                             # 1 年を超える空白では線を切る
    brk = np.flatnonzero(np.diff(pos) > 4) + 1
    xs = np.insert(t[pos].to_numpy().astype("datetime64[ns]"), brk, np.datetime64("NaT"))
    ys = np.insert(al[pos], brk, np.nan)
    ax.plot(xs, 100 * np.exp(ys - base), color=C_MUTED, lw=0.7, alpha=0.7)
    ax.scatter(t[ok], 100 * np.exp(al[ok] - base), s=5, color=C_MUTED, alpha=0.8, lw=0)
    # 青の実線: 季節調整済みの平滑値
    ax.plot(t, 100 * np.exp(tr["disp"]["as"][:, 0] - base), color=C_SERIES, lw=2)
    mu, v = h3.forecast_index(m, a, 4 * horizon_y)
    tf = pd.period_range(m["end_q"], periods=len(mu), freq="Q")
    s_f = np.asarray(m.get("seasonal", np.zeros(4)))[np.asarray(tf.quarter) - 1]
    tf = tf.to_timestamp()
    fb = tr["fc"]["af"][-1, 0]
    mu_sa = mu - s_f                                    # 季節効果を除いた予測(なめらか)
    # 帯は季節調整済みの予測を中心にした 90%(季節のギザギザは帯の幅に比べて小さい)
    ax.fill_between(tf, 100 * np.exp(mu_sa - fb - 1.645 * np.sqrt(v)),
                    100 * np.exp(mu_sa - fb + 1.645 * np.sqrt(v)), color=C_SERIES, alpha=0.12, lw=0)
    ax.plot(tf, 100 * np.exp(mu - fb), color=C_MUTED, lw=0.7, alpha=0.7)          # 季節効果込みの予測
    ax.plot(tf, 100 * np.exp(mu_sa - fb), color=C_SERIES, lw=2, ls="--")           # 季節調整済みの予測
    ax.set_xlim(t[0], tf[-1])
    ax.set_yscale("log")
    ax.grid(color=C_GRID, lw=0.6)


def plot_index(m, path, horizon_y=5):
    arts = sorted(m["trends"], key=lambda a: -m["hed"]["n_by_artist"][a])
    nc = 4; nr = int(np.ceil(len(arts) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.3 * nr))   # x 軸は作家ごと(最初のデータから)
    for ax, a in zip(axes.flat, arts):
        draw_index(ax, m, a, horizon_y)
        ax.set_title(a, fontsize=9, loc="left"); ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(arts):]:
        ax.axis("off")
    fig.suptitle("品質調整済み価格指数(現在=100, log 軸)  " + INDEX_LEGEND.format(h=horizon_y),
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_index_artists(m, folder, horizon_y=5):
    """作家ごとに 1 枚ずつ(figures/artists/<作家>.png)。"""
    for a in m["trends"]:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        draw_index(ax, m, a, horizon_y)
        n = int(m["hed"]["n_by_artist"][a]); g = m["drift"].loc[a, "growth_shrunk_y"]
        ax.set_title(f"{a}  品質調整済み価格指数(現在=100, log 軸)  落札 {n:,} 件 / 予測の年率 {g:+.1%}",
                     loc="left", fontsize=10)
        ax.text(0, -0.13, INDEX_LEGEND.format(h=horizon_y), transform=ax.transAxes, fontsize=7.5, color=C_TEXT2)
        fig.tight_layout(); fig.savefig(os.path.join(folder, f"{a}.png"), dpi=150); plt.close(fig)


def plot_drift(m, path):
    d = m["drift"].sort_values("growth_shrunk_y")
    yy = np.arange(len(d))
    g = lambda q: np.exp(4 * q) - 1
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.4))
    ax.errorbar(d["growth_raw_y"], yy + 0.15,
                xerr=[d["growth_raw_y"] - g(d["drift_raw_q"] - 1.96 * d["drift_raw_se_q"]),
                      g(d["drift_raw_q"] + 1.96 * d["drift_raw_se_q"]) - d["growth_raw_y"]],
                fmt="o", ms=4, color=C_MUTED, elinewidth=1.5, label="作家単独の推定 (95%)")
    ax.errorbar(d["growth_shrunk_y"], yy - 0.15,
                xerr=[d["growth_shrunk_y"] - g(d["drift_shrunk_q"] - 1.96 * d["drift_shrunk_se_q"]),
                      g(d["drift_shrunk_q"] + 1.96 * d["drift_shrunk_se_q"]) - d["growth_shrunk_y"]],
                fmt="o", ms=5, color=C_SERIES, elinewidth=2, label="市場平均へ縮小 (95%, 予測に使用)")
    mk = g(m["market"]["drift_market_q"])
    ax.axvline(mk, color=C_TEXT2, lw=1, ls=":")
    ax.text(mk, len(d) - 0.3, f" 市場平均 {mk:+.1%}", fontsize=8, color=C_TEXT2, va="bottom")
    ax.axvline(0, color=C_MUTED, lw=1)
    ax.set_yticks(yy); ax.set_yticklabels(d.index, fontsize=8)
    ax.set_xlim(-0.3, 0.6)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel(f"年率の価格成長(直近 {m['config']['DRIFT_WINDOW_Y']} 年の品質調整済み指数)")
    ax.set_title("作家別ドリフト: 単独推定と縮小推定", loc="left", fontsize=11)
    ax.grid(axis="x", color=C_GRID, lw=0.8); ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=h3.DATA_DIR, help="作家別 CSV のフォルダ(既定: data/clean)")
    a = ap.parse_args()
    if not os.environ.get(paths.ENV):               # 単独実行: モデルが変わるので新しい結果フォルダ
        print(f"[fit] 結果フォルダ: {paths.new_run('fit.py 単独実行')}")
    m = h3.fit_all(a.data_dir)
    with open(os.path.join(paths.out("model"), "model.pkl"), "wb") as f:
        pickle.dump(m, f)
    T, F = paths.out("tables"), paths.out("figures")
    common, by, summ, idx = tables(m)
    common.to_csv(os.path.join(T, "beta_common.csv"))
    by.to_csv(os.path.join(T, "beta_by_artist.csv"))
    summ.to_csv(os.path.join(T, "artist_summary.csv"))
    idx.drop(columns="n_lots").to_csv(os.path.join(T, "artist_index.csv"), index=False)
    pd.DataFrame({"effect_log": m["seasonal"], "se": m["seasonal_se"],
                  "multiplier": np.exp(m["seasonal"])},
                 index=pd.Index(["Q1", "Q2", "Q3", "Q4"], name="quarter")).to_csv(os.path.join(T, "seasonal.csv"))
    if m["calib"]:
        m["calib"]["premium"].to_csv(os.path.join(T, "buyer_premium.csv"), index=False)
        m["calib"]["rho_table"].to_csv(os.path.join(T, "rho_repeat_sales.csv"))
        m["calib"]["pairs"].to_csv(os.path.join(T, "repeat_sales_pairs.csv"), index=False)
    plot_beta(common, os.path.join(F, "1_beta_common.png"))
    plot_index(m, os.path.join(F, "2_artist_index.png"))
    plot_drift(m, os.path.join(F, "3_drift.png"))
    plot_index_artists(m, paths.out("artists"))
    print(f"[fit] R2={m['hed']['R2']:.3f}")
    with pd.option_context("display.width", 200):
        print("\n[artist]\n" + summ[["n_sold", "sigma_eps", "growth_raw_y", "growth_shrunk_y",
                                     "n_quarters_window"]].round(3).to_string())
    print(f"\n[out] {paths.run_dir()}/ に model/, tables/, figures/(作家別は figures/artists/)")


if __name__ == "__main__":
    main()
