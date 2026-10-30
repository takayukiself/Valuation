# -*- coding: utf-8 -*-
"""
state-space hedonic for contemporary-art auction prices
=======================================================
モデル(落札ロット i, 開催月 m=m(i)):

    log RP_i = mu_m + x_i' beta + eps_i,     eps_i ~ N(0, s2_eps)

    mu_m   = mu_{m-1} + kappa_{m-1} + eta_m       (local linear trend)
    kappa_m = kappa_{m-1} + zeta_m

mu_m は品質調整済みの対数価格「指数」そのもの(合成効果 x'beta を除いた純粋な時間変動)。
x'beta は時間不変のヘドニック premia(medium / house / place / size)。

推定は「beta を concentrate out して、trend だけ Kalman で smooth し、両者を整合するまで反復」。
 - beta を状態に入れた 1 パスの Kalman(TVP版)は 40 状態近くになり conventional filter が
   数値的に非正定になって発散する。実運用は fixed effect を回帰で消して trend のみ状態空間に置く。
   反復で不動点に収束させれば、旧2段コードの「2本が不整合」問題は消える。
Kalman(構造時系列)なので filtering・smoothing・予測が同じ枠から出る。

拡張(受賞歴・ギャラリー):
 - これらは x_i に列を足すだけで入る。ただし単一作家では「時刻の関数」= mu_m と完全共線で
   識別されない(受賞で Nara 全体が上がるのは mu の上昇と区別できない)。
   受賞/ギャラリー係数を出すには 20 作家のパネル(共通 market trend + 作家別効果 + 受賞×時点の
   横断変動)が要る。末尾の panel_design() 参照。
"""
import re, argparse, warnings, os
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.statespace.structural import UnobservedComponents
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

# ---------------- config ----------------
# numeraire = USD。理想は「取引日レートで換算」。以下の優先順で rate(=1通貨あたり USD)を決める:
#   1) fx_rates.csv があれば (year, currency) 別レートを使う  … 列: year,currency,rate
#   2) 無ければ下の定数マップ(2015–2024 頃の目安。log で ±0.3 程度ずれ得る近似)
#   3) どちらにも無い通貨は「換算不能」として除外し、件数を警告表示(黙って落とさない)
FX_TO_USD = {"USD": 1.0, "JPY": 1/150, "EUR": 1.08, "GBP": 1.27, "HKD": 0.128,
             "CNY": 0.14, "KRW": 0.00075, "TWD": 0.031, "SGD": 0.74, "CAD": 0.73}
FX_RATES_CSV = "fx_rates.csv"     # 年×通貨の実レート表があれば置く(無ければ定数)
CCY_UNIT  = "USD"

SIZE_REF_CM    = None             # None=中央値。mu をこのサイズの作品水準にする
MED_MINCOUNT   = 20               # 希少カテゴリを Other に畳む閾値
HOUSE_MINCOUNT = 30
PLACE_MINCOUNT = 30

USE_IMR = False                   # True で Heckman 逆ミルズ比を価格式に(強い除外制約がある時のみ)
HORIZON_M = 60                    # 予測(月)
R_DISCOUNT = 0.08                 # 要求収益率(年)
FEE_SELL   = 0.12                 # 売り手手数料


# ============================================================
# 1. 読み込み・クレンジング(Nara スキーマ; 他 19 作家も同形式想定)
# ============================================================
COLMAP = {
    "artist": ["Artist", "artist", "作家"],
    "motif":  ["Motif", "モチーフ", "motif"],
    "medium": ["Medium", "メディアム", "medium"],
    "date":   ["Auction_date", "開催日", "date"],
    "house":  ["Auction_house", "オークション", "house"],
    "place":  ["Auction_place", "City", "都市", "place"],
    "est_low":["Est_low", "Est下値", "est_low"],
    "est_high":["Est_high", "Est上値", "est_high"],
    "rp":     ["RP", "落札価格", "hammer"],
    "ccy":    ["Currency", "通貨", "ccy"],
    "size":   ["Size", "サイズ", "size"],
    "count":  ["Number", "作品数", "count"],
}


def _detect_header(path, scan=15):
    probe = pd.read_csv(path, header=None, nrows=scan, dtype=str)
    keys = {"RP", "Medium", "Auction_date", "Currency", "Size", "モチーフ", "通貨"}
    for i in range(len(probe)):
        cells = {str(v).strip() for v in probe.iloc[i].tolist()}
        if len(cells & keys) >= 2:
            return i
    return 0


def _resolve(df):
    low = {c.lower().strip(): c for c in df.columns}
    out = {}
    for k, cands in COLMAP.items():
        out[k] = next((c for c in cands if c in df.columns or c.lower() in low), None)
        if out[k] and out[k] not in df.columns:
            out[k] = low[out[k].lower()]
    return out


def _num(s):
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def _size_cm(v):
    if pd.isna(v):
        return np.nan
    txt = str(v); scale = 0.1 if "mm" in txt.lower() else 1.0
    nums = [float(x) * scale for x in re.findall(r"[-+]?\d*\.?\d+", txt)]
    nums = [n for n in nums if n > 0]
    return max(nums) if nums else np.nan


def _collapse(s, k, other="Other"):
    vc = s.value_counts()
    return s.where(s.isin(vc[vc >= k].index), other)


# ---- 通貨換算(監査可能) ----
def load_fx_table(path=FX_RATES_CSV):
    """year,currency,rate(=1通貨あたりUSD)の CSV があれば {(year,CCY):rate} を返す。"""
    if path and os.path.exists(path):
        t = pd.read_csv(path)
        t.columns = [c.lower().strip() for c in t.columns]
        return {(int(r.year), str(r.currency).upper().strip()): float(r.rate)
                for r in t.itertuples()}
    return None


def convert_to_usd(rp_raw, ccy, dates, fx_table=None, label="", warn=True):
    """
    生の実現価格を USD へ。年別表 > 定数マップ の順で rate を当てる。
    返り値: (usd 価格 Series, レポート DataFrame)。未対応通貨は NaN(=呼び出し側で除外)。
    """
    ccy = ccy.astype(str).str.upper().str.strip()
    yrs = pd.to_datetime(dates).dt.year
    if fx_table:
        rate = pd.Series([fx_table.get((int(y), c), np.nan) if pd.notna(y) else np.nan
                          for y, c in zip(yrs, ccy)], index=ccy.index)
        rate = rate.fillna(ccy.map(FX_TO_USD))          # 表に無ければ定数へフォールバック
        method = "year-table(+const fallback)"
    else:
        rate = ccy.map(FX_TO_USD)
        method = "constant"
    usd = rp_raw * rate
    rep = (pd.DataFrame({"currency": ccy, "rate": rate})
           .groupby("currency")
           .agg(n=("rate", "size"), rate=("rate", "first"),
                unmapped=("rate", lambda s: int(s.isna().sum())))
           .sort_values("n", ascending=False))
    unknown = sorted(ccy[rate.isna()].unique())
    if unknown and warn:
        print(f"[fx]{(' '+label) if label else ''} 換算不能で除外する通貨 {unknown} "
              f"({int(rate.isna().sum())}行) -> FX_TO_USD か fx_rates.csv に追加を")
    return usd, rep, method


def load(path):
    hdr = _detect_header(path)
    raw = pd.read_csv(path, header=hdr)
    raw = raw.loc[:, ~raw.columns.astype(str).str.contains("^Unnamed")]
    raw.columns = [str(c).strip() for c in raw.columns]
    col = _resolve(raw)
    for k in ["date", "rp"]:
        if col[k] is None:
            raise ValueError(f"必須列 {k} が無い。COLMAP に実列名を追加。")

    d = pd.DataFrame(index=raw.index)
    d["date"]   = pd.to_datetime(raw[col["date"]], errors="coerce")
    d["medium"] = (raw[col["medium"]].astype(str).str.strip()
                   .replace({"": "Unknown", "nan": "Unknown", "要確認": "Unknown"})
                   if col["medium"] else "Unknown")
    d["house"]  = raw[col["house"]].astype(str).str.strip() if col["house"] else "Unknown"
    d["place"]  = raw[col["place"]].astype(str).str.strip() if col["place"] else "Unknown"
    d["size_cm"] = raw[col["size"]].map(_size_cm) if col["size"] else np.nan
    d["number"]  = (_num(raw[col["count"]]).fillna(1.0).replace(0, 1.0)
                    if col["count"] else 1.0)
    ccy = (raw[col["ccy"]].astype(str).str.upper().str.strip()
           if col["ccy"] else pd.Series(CCY_UNIT, index=raw.index))

    rp_raw = _num(raw[col["rp"]])
    fx_table = load_fx_table()
    rp, crep, method = convert_to_usd(rp_raw, ccy, d["date"], fx_table)
    el = convert_to_usd(_num(raw[col["est_low"]]),  ccy, d["date"], fx_table, warn=False)[0] if col["est_low"] else np.nan
    eh = convert_to_usd(_num(raw[col["est_high"]]), ccy, d["date"], fx_table, warn=False)[0] if col["est_high"] else np.nan
    if crep["n"].sum() and len(crep) > 1:
        print(f"[fx] 通貨構成({method}): " +
              ", ".join(f"{c}:{int(r.n)}@{r.rate:.4g}" for c, r in crep.iterrows()))

    d = d[d["date"].notna()].copy()
    rp = rp.reindex(d.index)
    d["ccy_orig"] = ccy.reindex(d.index)               # 元通貨を保持(監査用)
    d["rp_orig"]  = rp_raw.reindex(d.index)            # 元の実現価格(換算前)
    d = d[rp > 0].copy()                       # 落札(RP>0)のみ。非落札 RP=0・換算不能は除外
    rp = rp.reindex(d.index)
    d["logRP"] = np.log(rp)
    d["est_mid"] = 0.5 * (pd.Series(el).reindex(d.index) + pd.Series(eh).reindex(d.index))

    med = d["size_cm"].median()
    d["size_cm"] = d["size_cm"].fillna(med if np.isfinite(med) else 50.0)
    ref = SIZE_REF_CM or d["size_cm"].median()
    d["ls"]  = np.log(d["size_cm"]) - np.log(ref)
    d["ls2"] = d["ls"] ** 2
    d["lest"] = np.log(d["est_mid"].where(d["est_mid"] > 0))
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()

    d["medium"] = _collapse(d["medium"], MED_MINCOUNT)
    d["house"]  = _collapse(d["house"],  HOUSE_MINCOUNT)
    d["place"]  = _collapse(d["place"],  PLACE_MINCOUNT)
    return d.sort_values("date").reset_index(drop=True), ref


# ============================================================
# 2. 設計行列(ダミーは最頻カテゴリを基準に落とす; 定数は mu が担う)
# ============================================================
CATS = ["medium", "house", "place"]
CONT = ["ls", "ls2"]              # log-size とその2次(lnum は Nara で変動無 -> 除外)


def build_design(sold_df, ref_levels=None):
    s = sold_df
    if ref_levels is None:
        ref_levels = {c: s[c].value_counts().idxmax() for c in CATS}
    parts, names = [], []
    for c in CATS:
        du = pd.get_dummies(s[c], prefix=c, dtype=float).drop(
            columns=[f"{c}_{ref_levels[c]}"], errors="ignore")
        parts.append(du); names += list(du.columns)
    parts.append(s[CONT].astype(float)); names += CONT
    X = pd.concat(parts, axis=1).astype(float)
    X = X.loc[:, X.std() > 0]                      # 全ゼロ列を除去
    return X, [n for n in names if n in X.columns], ref_levels


# ============================================================
# 3. concentrated hedonic + Kalman trend(反復で不動点)
# ============================================================
def _fit_trend(z, spec):
    """月次 z(NaN 可)に UnobservedComponents。spec ごとに 1 本。"""
    m = UnobservedComponents(z, level=spec["level"],
                             stochastic_level=spec.get("sl", True),
                             stochastic_trend=spec.get("st", False),
                             irregular=True)
    return m.fit(disp=False, maxiter=500)


def _select_trend(z):
    specs = [
        {"name": "local level",        "level": "local level",        "sl": True,  "st": False},
        {"name": "random walk + drift","level": "random walk with drift","sl": True,"st": False},
        {"name": "local linear trend", "level": "local linear trend", "sl": True,  "st": True},
        {"name": "smooth trend (IRW)", "level": "smooth trend",       "sl": False, "st": True},
    ]
    best = None
    for sp in specs:
        try:
            r = _fit_trend(z, sp)
            if np.isfinite(r.aic) and (best is None or r.aic < best[0]):
                best = (r.aic, r, sp)
        except Exception:
            continue
    return best


def fit_hedonic(d, max_iter=25, tol=1e-4):
    X, names, ref = build_design(d.copy())
    s = d.copy().reset_index(drop=True)
    y = s["logRP"].to_numpy()
    Xn = X.to_numpy()
    mon = s["month"]
    full_idx = pd.date_range(mon.min(), mon.max(), freq="MS")

    # 初期指数 = 生の月次平均
    mu_m = s.groupby("month")["logRP"].mean().reindex(full_idx)
    beta = np.zeros(Xn.shape[1])
    for it in range(max_iter):
        mu_i = mon.map(mu_m).to_numpy()
        beta_new, *_ = np.linalg.lstsq(Xn, y - mu_i, rcond=None)   # 定数無し回帰
        # 品質調整済み月次平均 -> Kalman trend
        s["_q"] = y - Xn @ beta_new
        z = s.groupby("month")["_q"].mean().reindex(full_idx)
        aic, tr, sp = _select_trend(z)
        mu_m = pd.Series(np.asarray(tr.smoothed_state[0]), index=full_idx)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new

    resid = y - mon.map(mu_m).to_numpy() - Xn @ beta
    sigma = float(resid.std(ddof=1))
    # beta の(生成回帰を無視した)近似 SE
    XtX_inv = np.linalg.pinv(Xn.T @ Xn)
    beta_cov = sigma**2 * XtX_inv
    beta_se = np.sqrt(np.diag(beta_cov))

    return {"names": names, "beta": beta, "beta_se": beta_se, "beta_cov": beta_cov,
            "sigma": sigma, "mu": mu_m, "trend": tr, "trend_spec": sp,
            "trend_aic": aic, "ref": ref, "X": X, "s": s, "resid": resid,
            "full_idx": full_idx, "adjR2": 1 - resid.var() / y.var()}


# ============================================================
# 5. 予測(Kalman ネイティブ)
# ============================================================
def forecast_trend(res, horizon_m):
    fc = res["trend"].get_forecast(steps=horizon_m)
    fut = pd.date_range(res["full_idx"][-1] + pd.offsets.MonthBegin(1),
                        periods=horizon_m, freq="MS")
    return {"future": fut,
            "mean": np.asarray(fc.predicted_mean),
            "var":  np.asarray(fc.se_mean) ** 2}


# ============================================================
# 6. 対象作品の評価
# ============================================================
def target_vector(res, tgt):
    """tgt の属性 -> 設計行ベクトル(未学習カテゴリは基準=0 に落ちる)。"""
    row = {n: 0.0 for n in res["names"]}
    for c in CATS:
        key = f"{c}_{tgt.get(c)}"
        if key in row:
            row[key] = 1.0
    ref_size = tgt.get("_ref_size")
    ls = np.log(tgt["size_cm"]) - np.log(ref_size)
    if "ls" in row:  row["ls"] = ls
    if "ls2" in row: row["ls2"] = ls ** 2
    return np.array([row[n] for n in res["names"]])


def value_target(res, fc, xstar, buy_price=None):
    """落札分のみ = 売れたという条件つきの価値(選択補正 Phi は使わない)。"""
    beta, sigma = res["beta"], res["sigma"]
    q = float(xstar @ beta)                          # x*'beta
    var_beta = float(xstar @ res["beta_cov"] @ xstar)
    mu_now = float(res["mu"].iloc[-1])
    # 現在の公正価値(対数正規補正)
    cur_med = np.exp(mu_now + q)
    cur_exp = np.exp(mu_now + q + 0.5 * (sigma**2 + var_beta))
    # 月次パス
    k = np.arange(1, len(fc["future"]) + 1)
    m_k = q + fc["mean"]
    s2_k = sigma**2 + fc["var"] + var_beta
    median = np.exp(m_k)
    expected = np.exp(m_k + 0.5 * s2_k)
    net = (1 - FEE_SELL) * expected                  # 手数料のみ(条件つき価値)
    net_disc = net / (1 + R_DISCOUNT) ** (k / 12.0)
    tv = pd.DataFrame({"k": k, "date": fc["future"], "median": median, "expected": expected,
                       "sd_log": np.sqrt(s2_k), "net_TV": net, "net_TV_disc": net_disc,
                       "lo95": np.exp(m_k - 1.96 * np.sqrt(s2_k)),
                       "hi95": np.exp(m_k + 1.96 * np.sqrt(s2_k))})
    k_star = int(tv.loc[tv["net_TV_disc"].idxmax(), "k"])
    sell_now = (1 - FEE_SELL) * cur_exp
    return {"q": q, "cur_med": cur_med, "cur_exp": cur_exp, "tv": tv,
            "k_star": k_star, "sell_now_disc": sell_now,
            "buy_price": buy_price if buy_price is not None else cur_exp}


# ============================================================
# 7. 図(4枚を個別 PNG で保存)
# ============================================================
def make_plots(res, fc, tv, xstar, tag="nara", outdir="."):
    os.makedirs(outdir, exist_ok=True)
    paths = []
    q = float(xstar @ res["beta"])
    s = res["s"]

    # (1) 品質調整済み価格指数
    fig, ax = plt.subplots(figsize=(9, 5.2))
    mu = res["mu"].dropna(); base = np.exp(mu.iloc[0])
    ax.plot(mu.index, np.exp(mu) / base * 100, color="C0")
    ax.set_title(f"{tag} (1) quality-adjusted price index [{res['trend_spec']['name']}]")
    ax.set_ylabel("index (first month = 100)"); ax.set_yscale("log"); ax.grid(alpha=0.3)
    p = os.path.join(outdir, f"{tag}_1_index.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (2) 対象作品: 観測(USD換算)+ 予測帯
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.scatter(s["date"], np.exp(s["logRP"]), s=8, alpha=0.15, color="0.5",
               label="realised price (USD換算)")
    hist_med = np.exp(res["mu"].dropna() + q)
    ax.plot(hist_med.index, hist_med.values, color="C0", lw=1.5, label="fitted median (target)")
    ax.plot(tv["date"], tv["median"], "--", color="C3", label="forecast median")
    ax.fill_between(tv["date"], tv["lo95"], tv["hi95"], color="C3", alpha=0.15, label="95%")
    ax.set_title(f"{tag} (2) target work: history & forecast"); ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel(f"{CCY_UNIT}"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    p = os.path.join(outdir, f"{tag}_2_forecast.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (3) ヘドニック係数
    fig, ax = plt.subplots(figsize=(9, 5.2))
    order = np.argsort(-np.abs(res["beta"]))[:12]
    nm = [res["names"][i] for i in order][::-1]
    bv = res["beta"][order][::-1]; be = res["beta_se"][order][::-1]
    ax.barh(nm, bv, xerr=1.96 * be, color="C2", alpha=0.85); ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"{tag} (3) hedonic premia beta (log points)"); ax.grid(alpha=0.3)
    p = os.path.join(outdir, f"{tag}_3_hedonic.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    # (4) 割引後純TV -> 推奨売却月
    fig, ax = plt.subplots(figsize=(9, 5.2))
    kmax = tv["net_TV_disc"].idxmax()
    ax.plot(tv["date"], tv["net_TV_disc"], color="C3")
    ax.axvline(tv.loc[kmax, "date"], color="k", ls="--", lw=0.8,
               label=f"sell {tv.loc[kmax,'date'].date()}")
    ax.set_title(f"{tag} (4) discounted net TV -> best sell month")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel(f"{CCY_UNIT}"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    p = os.path.join(outdir, f"{tag}_4_tv.png")
    fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)
    return paths


# ============================================================
#  panel（20作家）— 受賞/ギャラリー識別のための拡張スケッチ
# ============================================================
def panel_note():
    return ("受賞/ギャラリー係数を識別するには、複数作家を縦積みして\n"
            "  log RP_{a,i} = m_t + f_a + g_{a,t} + x_i'beta + award_{a,t}'γ + gallery_{a,t}'δ + eps\n"
            " m_t: 全作家共通の market trend(状態)、f_a: 作家固定効果、\n"
            " g_{a,t}: 作家別の緩やかな trend(状態)、award/gallery は (作家×時点) で横断変動。\n"
            " 単一作家だと award_{t} は m_t と共線で γ が出ない。パネルで初めて分離できる。")


# ============================================================
#  driver
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="/mnt/user-data/uploads/Yoshitomo_Nara.csv")
    ap.add_argument("--tag", default="nara")
    ap.add_argument("--medium", default="キャンバス")
    ap.add_argument("--house", default="Christie's")
    ap.add_argument("--place", default="Hong Kong")
    ap.add_argument("--size-cm", type=float, default=150.0)
    ap.add_argument("--buy-price", type=float, default=None)
    a = ap.parse_args()

    d, ref = load(a.csv)
    print(f"[data] {len(d)} sold lots (非落札は除外)  "
          f"{d.date.min().date()}–{d.date.max().date()}  ref_size={ref:.0f}cm  ({CCY_UNIT})")

    res = fit_hedonic(d)
    print(f"[hedonic] N_sold={len(res['s'])}  adjR2={res['adjR2']:.3f}  "
          f"sigma_eps={res['sigma']:.3f}  trend={res['trend_spec']['name']} "
          f"(AIC={res['trend_aic']:.1f})")
    mu = res["mu"].dropna()
    yrs = (mu.index[-1] - mu.index[0]).days / 365.25
    cagr = np.exp((mu.iloc[-1] - mu.iloc[0]) / yrs) - 1
    print(f"[index] {mu.index[0].date()}→{mu.index[-1].date()}  "
          f"x{np.exp(mu.iloc[-1]-mu.iloc[0]):.1f}  CAGR={cagr:.1%}")
    print("[beta] top premia (log points):")
    for i in np.argsort(-np.abs(res["beta"]))[:10]:
        print(f"    {res['names'][i]:<20} {res['beta'][i]:+.3f}  (se {res['beta_se'][i]:.3f})")

    fc = forecast_trend(res, HORIZON_M)
    tgt = {"medium": a.medium, "house": a.house, "place": a.place,
           "size_cm": a.size_cm, "_ref_size": ref}
    xstar = target_vector(res, tgt)

    val = value_target(res, fc, xstar, a.buy_price)
    print(f"\n[target] {a.medium} / {a.house} / {a.place} / {a.size_cm:.0f}cm  (条件つき=売れた場合)")
    print(f"    x*'beta={val['q']:+.3f}  現在の期待価格={val['cur_exp']:,.0f} {CCY_UNIT}"
          f"  (中央値 {val['cur_med']:,.0f})")
    k = val["k_star"]
    print(f"    推奨売却月 k*={k} ({val['tv'].loc[k-1,'date'].date()})  "
          f"割引後純TV={val['tv'].loc[k-1,'net_TV_disc']:,.0f}  vs 今売る={val['sell_now_disc']:,.0f}")
    print("[TV] 先頭6ヶ月:")
    with pd.option_context("display.float_format", lambda x: f"{x:,.0f}"):
        print(val["tv"].head(6)[["k", "date", "median", "expected", "net_TV_disc"]].to_string(index=False))

    pngs = make_plots(res, fc, val["tv"], xstar, a.tag)
    res["mu"].rename("mu").to_csv(f"{a.tag}_index.csv")
    val["tv"].to_csv(f"{a.tag}_target_tv.csv", index=False)
    print(f"\n[out] " + " / ".join(os.path.basename(p) for p in pngs) +
          f" / {a.tag}_index.csv / {a.tag}_target_tv.csv")
    print("\n[panel]\n" + panel_note())


if __name__ == "__main__":
    main()
