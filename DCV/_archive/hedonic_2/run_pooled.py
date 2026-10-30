# -*- coding: utf-8 -*-
"""
作家をまとめた分析(pooled / hierarchical panel)
================================================
data/ の全作家 CSV を縦積みして、階層トレンド型のヘドニックを推定する:

    log RP_{a,i} = m_t + g_{a,t} + x_i'beta ( + award_{a,t}'gamma + gallery_{a,t}'delta ) + eps

    m_t     : 全作家共通の market trend(状態; Kalman local linear trend)
    g_{a,t} : 作家 a 固有の trend 偏差(状態; Σ_a g_{a,t}=0 で共通分と分離)。作家水準もここが担う
    x'beta  : 全作家共通のヘドニック premia(medium/house/place/size)
    award/gallery : CSV に (作家×時点) の列がある時だけ x に入る -> gamma,delta

なぜ pooled が要るか:
    受賞やギャラリーは単一作家では「時刻の関数」= その作家の trend と共線で係数が出ない。
    複数作家を並べると、同じ時点でも作家により award/gallery が違う(横断変動)ので初めて分離できる。
    m_t と g_{a,t} の分離も同じ理屈(m は全作家共通、g は作家ごとにずれる成分)。

推定は単一作家版と同じ backfitting(固定効果は回帰で消し、trend だけ状態空間で smooth、反復):
    beta を concentrate out -> 共通 trend m を cross-artist 平均から smooth
                            -> 作家偏差 g を (作家平均 - m) から smooth  を不動点まで。
    beta を状態に積む完全一本 Kalman は次元が大きく非正定化するので採らない。
"""
import os, glob, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

import art_hedonic_ssm as A

warnings.filterwarnings("ignore")
DATA_DIR = "data"
OUT_DIR  = "out_pooled"
HORIZON_M = A.HORIZON_M
MIN_MONTHS_ARTIST = 24            # これ未満の作家は g_{a,t}=0(共通 trend に寄せる)
EXTRA_COVARIATES = []            # 例: ["award_major_cum", "gallery_bluechip"] CSV に来たら x へ


# ---------- 縦積みロード(カテゴリ畳みは pool 全体で後段) ----------
def load_pooled(data_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        hdr = A._detect_header(f)
        raw = pd.read_csv(f, header=hdr)
        raw = raw.loc[:, ~raw.columns.astype(str).str.contains("^Unnamed")]
        raw.columns = [str(c).strip() for c in raw.columns]
        col = A._resolve(raw)
        d = pd.DataFrame(index=raw.index)
        d["artist"] = (raw[col["artist"]].astype(str).str.strip() if col["artist"] else name)
        d["date"]   = pd.to_datetime(raw[col["date"]], errors="coerce")
        d["medium"] = (raw[col["medium"]].astype(str).str.strip()
                       .replace({"": "Unknown", "nan": "Unknown", "要確認": "Unknown"})
                       if col["medium"] else "Unknown")
        d["house"]  = raw[col["house"]].astype(str).str.strip() if col["house"] else "Unknown"
        d["place"]  = raw[col["place"]].astype(str).str.strip() if col["place"] else "Unknown"
        d["size_cm"] = raw[col["size"]].map(A._size_cm) if col["size"] else np.nan
        ccy = (raw[col["ccy"]].astype(str).str.upper().str.strip()
               if col["ccy"] else pd.Series("USD", index=raw.index))
        rp_raw = A._num(raw[col["rp"]])
        rp, crep, method = A.convert_to_usd(rp_raw, ccy, d["date"], A.load_fx_table(), label=name)
        if len(crep) > 1:
            print(f"  [{name}] 通貨({method}): " +
                  ", ".join(f"{c}:{int(r.n)}" for c, r in crep.iterrows()))
        for extra in EXTRA_COVARIATES:          # award/gallery 列があれば取り込む
            if extra in raw.columns:
                d[extra] = A._num(raw[extra])
        d = d[d["date"].notna()].copy()
        rp = rp.reindex(d.index)
        d["ccy_orig"] = ccy.reindex(d.index); d["rp_orig"] = rp_raw.reindex(d.index)
        d = d[rp > 0].copy(); rp = rp.reindex(d.index)      # 落札のみ・換算不能は除外
        d["logRP"] = np.log(rp)
        frames.append(d)
    if not frames:
        raise SystemExit(f"{data_dir}/ に CSV が無い。")
    df = pd.concat(frames, ignore_index=True)

    # サイズと log-size(基準=pool 中央値)
    med = df["size_cm"].median()
    df["size_cm"] = df["size_cm"].fillna(med if np.isfinite(med) else 50.0)
    ref = df["size_cm"].median()
    df["ls"]  = np.log(df["size_cm"]) - np.log(ref)
    df["ls2"] = df["ls"] ** 2
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    # カテゴリは pool 全体で畳む
    df["medium"] = A._collapse(df["medium"], A.MED_MINCOUNT)
    df["house"]  = A._collapse(df["house"],  A.HOUSE_MINCOUNT)
    df["place"]  = A._collapse(df["place"],  A.PLACE_MINCOUNT)
    return df.sort_values(["artist", "date"]).reset_index(drop=True), ref


# ---------- 月次系列(NaN 可)を Kalman で smooth ----------
def _smooth(series):
    sel = A._select_trend(series)
    if sel is None:
        return series.ffill().bfill().fillna(0.0), None
    _, tr, _ = sel
    return pd.Series(np.asarray(tr.smoothed_state[0]), index=series.index), tr


# ---------- 階層トレンド + 共通ヘドニックの backfitting ----------
def fit_pooled(df, max_iter=25, tol=1e-4):
    X, names, ref_lv = A.build_design(df)   # 共通ヘドニック(定数なし; 水準は m,g が担う)
    Xn = X.to_numpy()
    y = df["logRP"].to_numpy()
    artist = df["artist"].to_numpy()
    month = df["month"]
    grid = pd.date_range(month.min(), month.max(), freq="MS")
    artists = sorted(df["artist"].unique())

    # 初期化: m=全体月次平均, g=0
    m = df.groupby("month")["logRP"].mean().reindex(grid)
    m = _smooth(m)[0]
    g = {a: pd.Series(0.0, index=grid) for a in artists}

    def row_m(msr):  return month.map(msr).to_numpy()
    def row_g(gd):
        G = pd.concat({a: gd[a] for a in artists})       # MultiIndex (artist, month)
        return G.reindex(pd.MultiIndex.from_arrays([artist, month.to_numpy()])).fillna(0.0).to_numpy()

    beta = np.zeros(Xn.shape[1]); m_tr = None
    for it in range(max_iter):
        off = row_m(m) + row_g(g)
        beta_new, *_ = np.linalg.lstsq(Xn, y - off, rcond=None)
        r = y - Xn @ beta_new
        rp = pd.DataFrame({"artist": artist, "month": month.to_numpy(), "r": r})
        am = rp.groupby(["artist", "month"])["r"].mean()        # 作家×月 パネル
        # 共通 trend = 各月の cross-artist 平均を smooth
        zbar = am.groupby("month").mean().reindex(grid)
        m, m_tr = _smooth(zbar)
        # 作家偏差 = (作家月次 - m) を smooth。薄い作家は 0(共通へ)
        for a in artists:
            za = am.loc[a].reindex(grid) if a in am.index.get_level_values(0) else pd.Series(np.nan, index=grid)
            if za.notna().sum() >= MIN_MONTHS_ARTIST:
                g[a] = _smooth(za - m)[0]
            else:
                g[a] = pd.Series(0.0, index=grid)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new

    resid = y - row_m(m) - row_g(g) - Xn @ beta
    sigma = float(resid.std(ddof=1))
    XtX_inv = np.linalg.pinv(Xn.T @ Xn)
    beta_se = np.sqrt(np.diag(sigma**2 * XtX_inv))
    return {"names": names, "beta": beta, "beta_se": beta_se, "sigma": sigma,
            "m": m, "m_tr": m_tr, "g": g, "grid": grid, "artists": artists,
            "ref": ref_lv, "df": df,
            "adjR2": 1 - resid.var() / y.var(), "resid": resid,
            "n_by_artist": df.groupby("artist").size()}


def forecast_common(res, horizon_m):
    if res["m_tr"] is None:
        last = float(res["m"].dropna().iloc[-1])
        fut = pd.date_range(res["grid"][-1] + pd.offsets.MonthBegin(1), periods=horizon_m, freq="MS")
        return fut, np.full(horizon_m, last), np.zeros(horizon_m)
    fc = res["m_tr"].get_forecast(steps=horizon_m)
    fut = pd.date_range(res["grid"][-1] + pd.offsets.MonthBegin(1), periods=horizon_m, freq="MS")
    return fut, np.asarray(fc.predicted_mean), np.asarray(fc.se_mean) ** 2


def fit_twfe(df):
    """
    award/gallery 係数はこちらで推定する(two-way fixed effects の time-dummy hedonic)。
        log RP_{a,i} = const + alpha_t + f_a + x_i'beta + extras'gamma + eps
    time dummy alpha_t が共通の時間変動を非パラメトリックに吸収し、artist FE f_a が水準を吸収。
    残る award/gallery は「同一時点で作家により異なる」横断変動で識別される。
    (階層 trend 版の g_{a,t} は award を吸収してしまうので、係数はここから読む。)
    alpha_t を並べたものが古典的な time-dummy 価格指数(Rosen/de Haan 系)にもなる。
    """
    extras = [c for c in EXTRA_COVARIATES if c in df.columns]
    X, names, _ = A.build_design(df)
    blocks = [X.reset_index(drop=True)]; nm = list(X.columns)
    if extras:
        blocks.append(df[extras].reset_index(drop=True).astype(float)); nm += extras
    fe_a = pd.get_dummies(df["artist"], prefix="a", drop_first=True, dtype=float).reset_index(drop=True)
    fe_t = pd.get_dummies(df["month"],  prefix="t", drop_first=True, dtype=float).reset_index(drop=True)
    Xall = pd.concat(blocks + [fe_a, fe_t], axis=1)
    nm_all = nm + list(fe_a.columns) + list(fe_t.columns)
    import statsmodels.api as sm
    Z = sm.add_constant(Xall.to_numpy())
    ols = sm.OLS(df["logRP"].to_numpy(), Z).fit(cov_type="HC1")
    pos = {n: i + 1 for i, n in enumerate(nm_all)}          # +1: const
    beta = {n: (ols.params[pos[n]], ols.bse[pos[n]]) for n in nm}
    # time-dummy 指数(基準月=0)
    months = sorted(df["month"].unique())
    tindex = pd.Series(0.0, index=pd.DatetimeIndex(months))
    for c in fe_t.columns:
        mth = pd.Timestamp(c[2:])
        tindex.loc[mth] = ols.params[pos[c]]
    return {"ols": ols, "beta": beta, "extras": extras, "tindex": tindex,
            "adjR2": ols.rsquared_adj, "sigma": ols.resid.std(ddof=1)}


def make_plots(res, twfe=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = []

    # (1) 共通 market index(100 基準)+ 予測 + time-dummy 指数
    fig, ax = plt.subplots(figsize=(9, 5.4))
    m = res["m"].dropna(); base = np.exp(m.iloc[0])
    ax.plot(m.index, np.exp(m) / base * 100, color="k", lw=2, label="common (state-space)")
    fut, fm, fv = forecast_common(res, HORIZON_M)
    ax.plot(fut, np.exp(fm) / base * 100, "--", color="k")
    ax.fill_between(fut, np.exp(fm - 1.96*np.sqrt(fv)) / base * 100,
                    np.exp(fm + 1.96*np.sqrt(fv)) / base * 100, color="k", alpha=0.12)
    if twfe is not None:
        ti = twfe["tindex"]
        ax.plot(ti.index, np.exp(ti - ti.iloc[0]) * 100, color="C1", lw=1, alpha=0.8,
                label="common (time-dummy)")
    ax.set_yscale("log"); ax.set_title("(1) common market index + forecast")
    ax.set_ylabel("first month = 100"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    p = os.path.join(OUT_DIR, "pooled_1_common_index.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (2) 作家別 total index = m + g(100 基準)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for a in res["artists"]:
        tot = (res["m"] + res["g"][a]).dropna()
        if len(tot):
            ax.plot(tot.index, np.exp(tot - tot.iloc[0]) * 100, lw=1.0, label=a)
    ax.set_yscale("log"); ax.set_title("(2) per-artist total index  m + g")
    ax.set_ylabel("first month = 100"); ax.grid(alpha=0.3); ax.legend(fontsize=6, ncol=2)
    p = os.path.join(OUT_DIR, "pooled_2_artist_index.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (3) 作家偏差 g_{a,t}
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for a in res["artists"]:
        gg = res["g"][a].dropna()
        if gg.abs().sum() > 0:
            ax.plot(gg.index, gg.values, lw=1.0, label=a)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("(3) artist deviation g (log vs common)"); ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    p = os.path.join(OUT_DIR, "pooled_3_deviation.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (4) ヘドニック beta(TWFE; award/gallery を赤)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    src = twfe["beta"] if twfe is not None else \
        {n: (res["beta"][i], res["beta_se"][i]) for i, n in enumerate(res["names"])}
    extras = twfe["extras"] if twfe is not None else []
    items = sorted(src.items(), key=lambda kv: -abs(kv[1][0]))[:12][::-1]
    nm = [k for k, _ in items]; bv = [v[0] for _, v in items]; be = [v[1] for _, v in items]
    colors = ["C3" if k in extras else "C2" for k in nm]
    ax.barh(nm, bv, xerr=[1.96*e for e in be], color=colors, alpha=0.85)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title("(4) hedonic beta (TWFE; red = award/gallery)"); ax.grid(alpha=0.3)
    p = os.path.join(OUT_DIR, "pooled_4_beta.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df, ref = load_pooled(DATA_DIR)
    print(f"[pooled] {df['artist'].nunique()} artists, {len(df)} sold lots, "
          f"{df.date.min().date()}–{df.date.max().date()}, ref_size={ref:.0f}cm ({A.CCY_UNIT})")

    # --- (i) 階層 smooth trend: 指数・作家軌道・予測 ---
    res = fit_pooled(df)
    print(f"[fit] adjR2={res['adjR2']:.3f}  sigma_eps={res['sigma']:.3f}")
    m = res["m"].dropna()
    yrs = (m.index[-1] - m.index[0]).days / 365.25
    print(f"[common index] x{np.exp(m.iloc[-1]-m.iloc[0]):.1f}  "
          f"CAGR={np.exp((m.iloc[-1]-m.iloc[0])/yrs)-1:.1%}")

    # --- (ii) TWFE(artist+time FE): ヘドニック係数と award/gallery ---
    tw = fit_twfe(df)
    print(f"[TWFE] adjR2={tw['adjR2']:.3f}  sigma={tw['sigma']:.3f}")
    print("[hedonic beta] (TWFE, robust SE):")
    for n, (b, se) in sorted(tw["beta"].items(), key=lambda kv: -abs(kv[1][0]))[:10]:
        mark = " *award/gallery*" if n in tw["extras"] else ""
        print(f"    {n:<22} {b:+.3f} (se {se:.3f}){mark}")
    if tw["extras"]:
        print("  -> 受賞/ギャラリー係数(pool + time FE なので識別可):")
        for e in tw["extras"]:
            b, se = tw["beta"][e]
            print(f"     {e}: {b:+.3f} (se {se:.3f})")
    else:
        print("  (award/gallery 列は未検出。CSV に (作家×時点) 列を足し EXTRA_COVARIATES に登録すると係数が出る)")
    print("  注: 階層 trend の g_{a,t} は award を吸収するので、係数はこの TWFE から読む。")

    # 作家別サマリ(共通比の最終乖離と CAGR)
    rows = []
    for a in res["artists"]:
        tot = (res["m"] + res["g"][a]).dropna()
        if len(tot) < 2:
            continue
        yy = (tot.index[-1] - tot.index[0]).days / 365.25
        rows.append({"artist": a, "n_sold": int(res["n_by_artist"].get(a, 0)),
                     "dev_last_log": round(float(res["g"][a].dropna().iloc[-1]), 3),
                     "index_x": round(float(np.exp(tot.iloc[-1]-tot.iloc[0])), 2),
                     "CAGR": round(float(np.exp((tot.iloc[-1]-tot.iloc[0])/yy)-1), 4)})
    tab = pd.DataFrame(rows).set_index("artist")
    tab.to_csv(os.path.join(OUT_DIR, "artist_summary.csv"))
    res["m"].rename("m_common").to_csv(os.path.join(OUT_DIR, "common_index.csv"))
    pd.DataFrame({a: res["g"][a] for a in res["artists"]}).to_csv(os.path.join(OUT_DIR, "artist_deviation_g.csv"))
    print("\n" + tab.to_string())

    pngs = make_plots(res, tw)
    print(f"\n[out] " + " / ".join(os.path.basename(p) for p in pngs) +
          f"  ( {OUT_DIR}/ )  + common_index.csv / artist_deviation_g.csv / artist_summary.csv")


if __name__ == "__main__":
    main()
