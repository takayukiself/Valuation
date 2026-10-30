# -*- coding: utf-8 -*-
"""
Yayoi Kusama : RP(落札価格, 非落札=0) の hedonic regression -> 月次の将来価格・TV・売却時刻
------------------------------------------------------------------------------------
論文(Karato 2020)は HP に Type II Tobit。手元データは RP しか無いが、
RP は「落札されれば実現価格、されなければ 0」なので HP と同じ構造(sold/unsold の selection)。

設計の核 (旧コードとの違い):
  価格の時間動学を「集計中央値の SARIMA」ではなく
  「ヘドニック残差から作る月次の品質調整済み指数 δ_m」の SARIMA で出す。
  対象作品の属性 x* は q(x*)=α+x*'γ として同じ時間パス δ に加える(log空間で加法)。
  => 予測プロット・TV・売却判断がすべて 1 本のモデルから出る(旧コードは2本が不整合だった)。

パイプライン:
  (1) RP を JPY 統一(定数レート) / 任意で 作品数 で割る
  (2) sold = 1[RP>0]。 probit(sold ~ 属性+Est) で selection、λ=inverse Mills を outcome に
  (3) outcome OLS: logRP ~ 属性(+λ)  … 時間項は入れない
        残差 e_i = logRP_i - (α+x_i'γ+θλ_i) = (時間水準の偏差) + idio
        δ_m = 月ごとの e_i 平均 = 品質調整済み月次価格指数(合成効果を除去済み)
        σ = 月内残差 e_i-δ_{m(i)} の SD (idio)
  (4) δ_m を SARIMA で月次外挿 -> δ̂_{T+k}, Var_k
  (5) 対象作品 x* の月次予測 logP:  m_k = predict(x*) + δ̂_{T+k},  s²_k = σ² + Var_k
        TV_k(期待価格) = exp(m_k + ½ s²_k)  … 対数正規補正
        純TV = (1-φ)·Φ(x*)·TV_k        … 手数料と落札確率
  (6) 割引後純TV を月次で最大化 -> 売却推奨月 k*  / 最適停止ラティスで確認
"""

import argparse, re, warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
import statsmodels.formula.api as smf
from statsmodels.tsa.statespace.sarimax import SARIMAX
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)

# ==================================================================
# CONFIG
# ==================================================================
CSV_PATH = "Yayoi_Kusama.csv"

# 通貨 -> JPY (定数レート。理想は取引日の為替。実験用に決め打ち)
FX_TO_JPY = {"JPY": 1.0, "USD": 150.0, "EUR": 162.0, "HKD": 19.2,
             "CAD": 108.0, "KRW": 0.11, "GBP": 190.0, "CNY": 21.0}

R_DISCOUNT = 0.08     # 要求収益率 r (年)
FEE_SELL   = 0.12     # 売り手手数料 φ
CARRY_RATE = 0.015    # 年間保有コスト(取得額比)。金額指定は CARRY_ABS
CARRY_ABS  = None

HORIZON_YEARS = 10        # 何年先まで(=月次 120 点)
HORIZON_M     = HORIZON_YEARS * 12
N_MC          = 20_000

DIVIDE_BY_WORKCOUNT   = False  # True で RP/作品数 を価格に使う
USE_WORKCOUNT_REG     = False  # True で log(作品数) を説明変数に追加
USE_IMR               = False  # True で Heckman の逆ミルズ比を価格式に入れる(強い除外制約がある時のみ)
INCLUDE_EST_IN_OUTCOUNT = False  # True で Est を価格式にも入れる(内生。既定はFalse=selectionのみ)

# 予測対象の 1 作品。None は最頻/中央値で自動補完。Est/通貨 は selection と Φ に使う。
TARGET_WORK = {
    "motif": "Pumpkin", "medium": None, "house": None, "city": None,
    "size_cm": 162.0, "est_low": None, "est_high": None, "currency": "JPY",
    "work_count": 1,
}
BUY_PRICE_JPY = None      # 取得検討価格。None なら現在の中央値推定を代入


def parse_args():
    p = argparse.ArgumentParser(description="Kusama RP monthly valuation")
    for k in ["motif", "medium", "house", "city", "currency"]:
        p.add_argument(f"--{k}", default=TARGET_WORK[k])
    p.add_argument("--size-cm", type=float, default=TARGET_WORK["size_cm"])
    p.add_argument("--est-low", type=float, default=TARGET_WORK["est_low"])
    p.add_argument("--est-high", type=float, default=TARGET_WORK["est_high"])
    p.add_argument("--work-count", type=float, default=TARGET_WORK["work_count"])
    p.add_argument("--buy-price-jpy", type=float, default=BUY_PRICE_JPY)
    p.add_argument("--required-return", type=float, default=R_DISCOUNT)
    p.add_argument("--seller-fee", type=float, default=FEE_SELL)
    p.add_argument("--carry-rate", type=float, default=CARRY_RATE)
    p.add_argument("--carry-abs", type=float, default=CARRY_ABS)
    p.add_argument("--divide-by-workcount", action="store_true", default=DIVIDE_BY_WORKCOUNT)
    return p.parse_args()


# ==================================================================
# 1. 読み込み・クレンジング
# ==================================================================
COLMAP = {
    "motif":    ["モチーフ", "モチーフ１", "モチーフ1", "motif", "subject"],
    "medium":   ["メディアム", "メディウム", "medium", "technique"],
    "date":     ["開催日", "オークション開催日", "date", "sale_date"],
    "house":    ["オークション", "オークションハウス", "auction", "house"],
    "city":     ["City", "city", "都市"],
    "est_low":  ["Est下値", "EST下値", "est_low", "low"],
    "est_high": ["Est上値", "EST上値", "est_high", "high"],
    "rp":       ["RP", "落札価格", "realised", "realized", "hammer", "HP"],
    "currency": ["通貨", "currency", "ccy"],
    "size":     ["サイズ", "size", "dimensions", "寸法"],
    "count":    ["作品数", "count", "lot_size", "edition"],
}


def detect_header(path, max_scan=15):
    """ヘッダ行(既知の列名を含む行)を自動検出。B列開始や先頭の飾り行に対応。"""
    probe = pd.read_csv(path, header=None, nrows=max_scan, dtype=str)
    keys = {"RP", "モチーフ", "通貨", "サイズ", "メディアム", "開催日"}
    for i in range(len(probe)):
        cells = set(str(v).strip() for v in probe.iloc[i].tolist())
        if len(cells & keys) >= 2:
            return i
    return 0


def resolve_columns(df):
    lower = {c.lower().strip(): c for c in df.columns}
    out = {}
    for key, cands in COLMAP.items():
        found = None
        for cand in cands:
            if cand in df.columns:
                found = cand; break
            if cand.lower() in lower:
                found = lower[cand.lower()]; break
        out[key] = found
    return out


def parse_size_cm(s):
    if pd.isna(s):
        return np.nan
    txt = str(s)
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", txt)]
    scale = 0.1 if "mm" in txt.lower() else 1.0
    dims = [n * scale for n in nums if n > 0]
    return max(dims) if dims else np.nan


def clean_cat(series):
    s = series.astype(str).str.strip()
    return s.replace({"": "Unknown", "nan": "Unknown", "NaN": "Unknown", "None": "Unknown"})


def load_and_clean(path, divide_by_workcount):
    hdr = detect_header(path)
    raw = pd.read_csv(path, header=hdr)
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = resolve_columns(raw)
    for k in ["date", "rp"]:
        if cols[k] is None:
            raise ValueError(f"必須列 '{k}' が見つからない。COLMAP に実際の列名を追加して。")

    df = pd.DataFrame(index=raw.index)
    df["date"]   = pd.to_datetime(raw[cols["date"]], errors="coerce")
    df["motif"]  = clean_cat(raw[cols["motif"]])  if cols["motif"]  else "Unknown"
    df["medium"] = clean_cat(raw[cols["medium"]]) if cols["medium"] else "Unknown"
    df["house"]  = clean_cat(raw[cols["house"]])  if cols["house"]  else "Unknown"
    df["city"]   = clean_cat(raw[cols["city"]])   if cols["city"]   else "Unknown"
    df["size_cm"] = raw[cols["size"]].map(parse_size_cm) if cols["size"] else np.nan
    df["currency"] = (raw[cols["currency"]].astype(str).str.upper().str.strip()
                      if cols["currency"] else "JPY")

    def num(col):
        if not col:
            return pd.Series(np.nan, index=raw.index)
        v = raw[col].astype(str).str.replace(",", "", regex=False).str.strip()
        return pd.to_numeric(v, errors="coerce")

    fx = df["currency"].map(FX_TO_JPY)
    if fx.isna().any():
        miss = sorted(df.loc[fx.isna(), "currency"].unique())
        print(f"[warn] FX 未定義の通貨 {miss} -> 該当行を除外(FX_TO_JPY に追加を)")
    rp_raw = num(cols["rp"])
    df["count"] = num(cols["count"]).fillna(1.0).replace(0, 1.0) if cols["count"] else 1.0

    df["rp_jpy"] = rp_raw * fx
    if divide_by_workcount:
        df["rp_jpy"] = df["rp_jpy"] / df["count"]
    df["est_low_jpy"]  = num(cols["est_low"])  * fx
    df["est_high_jpy"] = num(cols["est_high"]) * fx

    df["year"]    = df["date"].dt.year
    df["month"]   = df["date"].dt.to_period("M").dt.to_timestamp()
    df["quarter"] = df["date"].dt.quarter

    # RP=0(または欠損) を非落札とする
    df["sold"] = (df["rp_jpy"].notna() & (df["rp_jpy"] > 0)).astype(int)
    df["logP"] = np.where(df["sold"] == 1, np.log(df["rp_jpy"].where(df["rp_jpy"] > 0)), np.nan)

    df = df[df["date"].notna() & fx.notna()].copy()
    df["year"] = df["year"].astype(int)

    med = df["size_cm"].median()
    df["size_cm"] = df["size_cm"].fillna(med if np.isfinite(med) else 60.0)
    df["log_size"] = np.log(df["size_cm"])
    df["log_count"] = np.log(df["count"])

    df["est_mid"] = df[["est_low_jpy", "est_high_jpy"]].mean(axis=1)
    df["log_estmid"] = np.log(df["est_mid"].where(df["est_mid"] > 0))
    return df, cols


# ==================================================================
# 2-3. hedonic + selection、月次品質調整指数 δ_m
# ==================================================================
def collapse_rare(s, min_count=8, other="Other"):
    vc = s.value_counts()
    keep = vc[vc >= min_count].index
    return s.where(s.isin(keep), other)


def fit_hedonic_and_index(df):
    d = df.copy()
    for c in ["motif", "medium", "house", "city"]:
        d[c] = collapse_rare(d[c])

    chars = "C(motif) + C(medium) + C(house) + C(city) + log_size"
    if USE_WORKCOUNT_REG:
        chars += " + log_count"

    # ---- selection: probit(sold ~ 属性 + 除外制約 log_estmid) ----
    excl = "log_estmid" if d["log_estmid"].notna().sum() > 0.5 * len(d) else None
    sel_formula = "sold ~ " + chars + (f" + {excl}" if excl else "")
    dsel = d.copy()
    if excl:
        dsel[excl] = dsel[excl].fillna(dsel[excl].median())

    has_sel = (d["sold"].nunique() > 1) and (d["sold"].mean() < 0.999)
    probit = None
    if has_sel:
        try:
            probit = smf.probit(sel_formula, data=dsel).fit(disp=False, maxiter=300)
            xb = probit.fittedvalues
            Phi = np.clip(stats.norm.cdf(xb), 1e-9, 1.0)
            dsel["IMR"] = stats.norm.pdf(xb) / Phi
            if not np.isfinite(dsel["IMR"]).all():
                has_sel = False
        except Exception as e:
            print(f"[info] probit 失敗({e}) -> selection 省略"); has_sel = False
    if not has_sel:
        dsel["IMR"] = 0.0
    sale_prob_mean = float(np.mean(stats.norm.cdf(probit.fittedvalues))) if has_sel else float(d["sold"].mean())

    # ---- outcome: OLS logP ~ 属性(+IMR)  … 時間項なし ----
    dsold = dsel[dsel["sold"] == 1].copy()
    use_imr = has_sel and USE_IMR
    out_formula = "logP ~ " + chars + (" + IMR" if use_imr else "")
    if INCLUDE_EST_IN_OUTCOUNT and d["log_estmid"].notna().sum() > 0.5 * len(d):
        dsold["log_estmid"] = dsold["log_estmid"].fillna(dsold["log_estmid"].median())
        out_formula += " + log_estmid"
    ols = smf.ols(out_formula, data=dsold).fit()

    # 属性 x'γ だけを引いた水準 y_i = logP - x'γ = α + 時間 (+θλ) + idio
    # (α と選択水準を δ に残す。対象作品では x*'γ だけ足すので不整合が起きない)
    alpha = float(ols.params.get("Intercept", 0.0))
    theta = float(ols.params.get("IMR", 0.0)) if use_imr else 0.0
    dsold = dsold.copy()
    dsold["y"] = ols.resid + alpha + theta * dsold["IMR"]
    # 月次指数 δ_m = 月ごとの y 平均(品質調整済み・合成効果除去済み、水準込み)
    delta = dsold.groupby("month")["y"].mean().sort_index()
    dsold["idio"] = dsold["y"] - dsold["month"].map(delta)
    sigma = float(dsold["idio"].std(ddof=1))

    levels = {c: sorted(dsold[c].unique()) for c in ["motif", "medium", "house", "city"]}
    return {"ols": ols, "probit": probit, "has_sel": has_sel, "sigma": sigma,
            "alpha": alpha, "delta": delta, "d": d, "dsold": dsold, "levels": levels,
            "sale_prob_mean": sale_prob_mean, "excl": excl}


# ==================================================================
# 4. δ_m を SARIMA で月次外挿
# ==================================================================
def select_sarima(series):
    cand = []
    for p in range(3):
        for dd in range(2):
            for q in range(3):
                trends = ["c"] if dd == 0 else ["n", "t"]
                for tr in trends:
                    try:
                        r = SARIMAX(series, order=(p, dd, q), trend=tr,
                                    enforce_stationarity=False,
                                    enforce_invertibility=False).fit(disp=False, maxiter=300)
                        if np.isfinite(r.aic):
                            cand.append((r.aic, r, (p, dd, q), tr))
                    except Exception:
                        continue
    if not cand:
        return None, None
    aic, r, order, tr = min(cand, key=lambda x: x[0])
    return r, {"order": order, "trend": tr, "aic": float(aic)}


def forecast_index(delta, horizon_m):
    """δ_m を月次外挿。欠測月は NaN で埋めて状態空間に処理させる。"""
    full_idx = pd.date_range(delta.index.min(), delta.index.max(), freq="MS")
    s = delta.reindex(full_idx)                    # 欠測月= NaN
    s.index.freq = "MS"
    last = s.index[-1]
    fut = pd.date_range(last + pd.offsets.MonthBegin(1), periods=horizon_m, freq="MS")

    r, sel = None, None
    if s.notna().sum() >= 10:
        r, sel = select_sarima(s)
    if r is None:                                   # フォールバック: drift + RW
        d = s.dropna().values
        mu = float(np.mean(np.diff(d))) if len(d) > 2 else 0.0
        sd = float(np.std(np.diff(d), ddof=1)) if len(d) > 2 else 0.1
        k = np.arange(1, horizon_m + 1)
        mean = d[-1] + k * mu
        var = k * sd**2
        method = "drift+RW fallback"
    else:
        pred = r.get_forecast(steps=horizon_m)
        mean = pred.predicted_mean.to_numpy()
        se = pred.se_mean.to_numpy()
        var = se**2
        method = f"SARIMA{sel['order']} trend={sel['trend']} (AIC={sel['aic']:.1f})"

    # 長期の分散爆発を抑える(短い指数系列対策)
    var = np.minimum(var, (0.75)**2 * np.arange(1, horizon_m + 1) / 12 + 0.25)
    return {"future": fut, "mean": mean, "var": var, "method": method,
            "delta_last": float(s.dropna().values[-1]),
            "monthly_index": s}


# ==================================================================
#  対象作品 q(x*) と Φ(x*)
# ==================================================================
def build_target(res, tgt):
    d, lv = res["d"], res["levels"]
    def pick(name, val):
        col = collapse_rare(d[name]); mode = col.mode().iloc[0]
        if val is None: return mode
        if val in lv[name]: return val
        print(f"[warn] {name}='{val}' 未学習 -> 最頻 '{mode}'"); return mode
    size_cm = tgt["size_cm"] if tgt["size_cm"] is not None else float(d["size_cm"].median())
    wc = tgt.get("work_count") or 1.0
    # Est を JPY へ(対象通貨で)
    fx = FX_TO_JPY.get(str(tgt.get("currency", "JPY")).upper(), 1.0)
    est_mid = None
    if tgt.get("est_low") and tgt.get("est_high"):
        est_mid = 0.5 * (tgt["est_low"] + tgt["est_high"]) * fx
    log_estmid = np.log(est_mid) if est_mid else float(d["log_estmid"].median())

    row = {"motif": pick("motif", tgt["motif"]), "medium": pick("medium", tgt["medium"]),
           "house": pick("house", tgt["house"]), "city": pick("city", tgt["city"]),
           "log_size": np.log(size_cm), "log_count": np.log(wc),
           "log_estmid": log_estmid, "IMR": 0.0}
    trow = pd.DataFrame([row])

    # 属性プレミアム x*'γ = predict(IMR=0) - α  (α と選択水準は δ に含めてあるので引く)
    q = float(res["ols"].predict(trow).iloc[0]) - res["alpha"]
    # Φ(x*): probit で対象の落札確率
    if res["has_sel"]:
        Phi = float(res["probit"].predict(trow).iloc[0])
    else:
        Phi = res["sale_prob_mean"]
    return trow, size_cm, q, Phi


# ==================================================================
# 5. 月次 TV
# ==================================================================
def tv_monthly(res, fc, q, Phi):
    sigma = res["sigma"]
    k = np.arange(1, HORIZON_M + 1)
    m = q + fc["mean"]                       # 月次 log 価格の平均
    s2 = sigma**2 + fc["var"]                # 分散(idio + 指数外挿)
    median = np.exp(m)
    expected = np.exp(m + 0.5 * s2)          # 対数正規補正
    net = (1 - FEE_SELL) * Phi * expected
    disc = (1 + R_DISCOUNT) ** (k / 12.0)
    net_disc = net / disc
    return pd.DataFrame({"k": k, "date": fc["future"], "median": median,
                         "expected": expected, "net_TV": net, "net_TV_disc": net_disc,
                         "sd_log": np.sqrt(s2)})


# ==================================================================
# 6. 最適停止(月次ラティス) : いつ売るか
# ==================================================================
def optimal_stopping(res, fc, q, Phi):
    sigma = res["sigma"]
    dser = fc["monthly_index"].dropna().values
    mu = float(np.mean(np.diff(dser))) if len(dser) > 2 else 0.0
    sI = float(np.std(np.diff(dser), ddof=1)) if len(dser) > 2 else 0.1
    d0 = fc["delta_last"]
    disc = (1 + R_DISCOUNT) ** (-1 / 12.0)
    carry_m = (CARRY_ABS / 12.0) if CARRY_ABS is not None else \
              CARRY_RATE / 12.0 * np.exp(q + d0)
    H = HORIZON_M
    node = lambda i, j: d0 + i * mu + (2 * j - i) * sI
    sell = lambda dd: (1 - FEE_SELL) * Phi * np.exp(q + dd + 0.5 * sigma**2)

    V = {(H, j): sell(node(H, j)) for j in range(H + 1)}
    decision_now, k_star_hold = None, None
    for i in range(H - 1, -1, -1):
        for j in range(i + 1):
            sv = sell(node(i, j))
            cont = disc * 0.5 * (V[(i + 1, j + 1)] + V[(i + 1, j)]) - carry_m
            V[(i, j)] = max(sv, cont)
        if i == 0:
            sv = sell(node(0, 0))
            cont = disc * 0.5 * (V[(1, 1)] + V[(1, 0)]) - carry_m
            decision_now = "SELL now" if sv >= cont else "HOLD"
    return {"decision_now": decision_now, "mu_m": mu, "sigma_I_m": sI}


# ==================================================================
# 4b. Monte Carlo (年マークで IRR, 月次で P(NPV<0))
# ==================================================================
def npv_vec(rate, cf):                       # cf: (N, T+1)
    t = np.arange(cf.shape[1])
    rate = np.asarray(rate, dtype=float)
    if rate.ndim == 0:
        disc = (1 + rate) ** t               # (T+1,)
    else:
        disc = (1 + rate)[:, None] ** t[None, :]   # (N, T+1)
    return (cf / disc).sum(axis=1)


def irr_vec(cf, lo=-0.9, hi=1.0, it=60):     # 月次IRR(ベクトル化二分法)
    flo, fhi = npv_vec(lo, cf), npv_vec(hi, cf)
    ok = np.isfinite(flo) & np.isfinite(fhi) & (flo * fhi < 0)
    L = np.full(cf.shape[0], lo); Hh = np.full(cf.shape[0], hi)
    for _ in range(it):
        M = 0.5 * (L + Hh); fM = npv_vec(M, cf)
        pos = fM > 0
        L = np.where(pos, M, L); Hh = np.where(pos, Hh, M)
    r = 0.5 * (L + Hh)
    r[~ok] = np.nan
    return r


def simulate(res, fc, q, Phi, buy_price, K):
    """売却月 K(月) の投資を N_MC 本。未落札は翌月に持ち越して売る。"""
    sigma = res["sigma"]
    mean_K = fc["mean"][K - 1]; var_K = fc["var"][K - 1]
    carry_m = (CARRY_ABS / 12.0) if CARRY_ABS is not None else CARRY_RATE / 12.0 * buy_price
    N = N_MC
    dK = mean_K + np.sqrt(var_K) * RNG.standard_normal(N)
    P = np.exp(q + dK + sigma * RNG.standard_normal(N))
    sold = RNG.random(N) < Phi
    cf = np.zeros((N, K + 2))
    cf[:, 0] = -buy_price
    cf[:, 1:K + 1] -= carry_m
    recv = (1 - FEE_SELL) * P
    cf[np.arange(N), np.where(sold, K, K)] += np.where(sold, recv, 0.0)
    # 未落札: 翌月に価格を1歩進めて売る
    dK2 = dK + fc["mean"][min(K, HORIZON_M - 1)] - mean_K  # 近似の1歩
    P2 = np.exp(q + dK2 + sigma * RNG.standard_normal(N))
    cf[~sold, K] -= carry_m
    cf[~sold, K + 1] += (1 - FEE_SELL) * P2[~sold]
    r_month = (1 + R_DISCOUNT) ** (1 / 12.0) - 1
    npvs = npv_vec(r_month, cf)
    return npvs, cf


# ==================================================================
#  ドライバ
# ==================================================================
def main():
    global R_DISCOUNT, FEE_SELL, CARRY_RATE, CARRY_ABS, TARGET_WORK, BUY_PRICE_JPY
    a = parse_args()
    TARGET_WORK = {"motif": a.motif, "medium": a.medium, "house": a.house,
                   "city": a.city, "size_cm": a.size_cm, "est_low": a.est_low,
                   "est_high": a.est_high, "currency": a.currency, "work_count": a.work_count}
    BUY_PRICE_JPY = a.buy_price_jpy
    R_DISCOUNT, FEE_SELL, CARRY_RATE, CARRY_ABS = \
        a.required_return, a.seller_fee, a.carry_rate, a.carry_abs

    df, cols = load_and_clean(CSV_PATH, a.divide_by_workcount)
    print(f"[data] {len(df)} lots, sold={df['sold'].sum()} ({df['sold'].mean():.1%}), "
          f"{df['date'].min().date()}–{df['date'].max().date()}, "
          f"price={'RP/作品数' if a.divide_by_workcount else 'RP'}")

    res = fit_hedonic_and_index(df)
    ols = res["ols"]
    print(f"[hedonic] N_sold={int(ols.nobs)}  adjR2={ols.rsquared_adj:.3f}  "
          f"sigma(σ)={res['sigma']:.3f}  meanΦ={res['sale_prob_mean']:.3f}  "
          f"months(index)={res['delta'].shape[0]}")
    if res["has_sel"] and USE_IMR and "IMR" in ols.params.index:
        print(f"[hedonic] IMR coef(θ=ρσ)={ols.params['IMR']:.3f} (p={ols.pvalues['IMR']:.3f})")

    fc = forecast_index(res["delta"], HORIZON_M)
    print(f"[index-forecast] {fc['method']}  δ_last={fc['delta_last']:+.3f}")

    trow, size_cm, q, Phi = build_target(res, TARGET_WORK)
    current_median = np.exp(q + fc["delta_last"])
    buy_price = BUY_PRICE_JPY if BUY_PRICE_JPY is not None else current_median
    print(f"[target] size={size_cm:.0f}cm  motif={trow['motif'].iloc[0]}  "
          f"medium={trow['medium'].iloc[0]}  house={trow['house'].iloc[0]}  Φ(x*)={Phi:.3f}")
    print(f"[target] q(x*)={q:.3f}  現在の中央値推定={current_median:,.0f} JPY  "
          f"取得価格={buy_price:,.0f} JPY")

    tv = tv_monthly(res, fc, q, Phi)
    k_star = int(tv.loc[tv["net_TV_disc"].idxmax(), "k"])
    sell_now_disc = (1 - FEE_SELL) * Phi * np.exp(q + fc["delta_last"] + 0.5 * res["sigma"]**2)
    print(f"\n[TV monthly] 先頭12ヶ月と推奨月")
    with pd.option_context("display.float_format", lambda x: f"{x:,.0f}"):
        print(tv.head(12)[["k", "date", "median", "expected", "net_TV", "net_TV_disc"]]
              .to_string(index=False))
    print(f"  ...\n  推奨売却月 k*={k_star} ({tv.loc[k_star-1,'date'].date()}) "
          f"割引後純TV={tv.loc[k_star-1,'net_TV_disc']:,.0f}  "
          f"vs 今売る={sell_now_disc:,.0f} JPY")

    st = optimal_stopping(res, fc, q, Phi)
    print(f"[optimal stopping] 現時点: {st['decision_now']}  "
          f"(月次 μ={st['mu_m']:+.4f}, σ_I={st['sigma_I_m']:.4f})")

    # Monte Carlo: 年マークで IRR/P、月次で P(NPV<0)
    print(f"\n[Monte Carlo]  (年マーク)")
    rows = []
    for h in range(1, HORIZON_YEARS + 1):
        npvs, cf = simulate(res, fc, q, Phi, buy_price, h * 12)
        irr_m = irr_vec(cf); irr_a = (1 + irr_m) ** 12 - 1
        iv = irr_a[np.isfinite(irr_a)]
        rows.append({"year": h, "E[NPV]": np.mean(npvs), "median[NPV]": np.median(npvs),
                     "P(NPV<0)": np.mean(npvs < 0),
                     "E[IRR]": np.mean(iv) if len(iv) else np.nan,
                     "P(IRR<r)": np.mean(iv < R_DISCOUNT) if len(iv) else np.nan})
    mc = pd.DataFrame(rows)
    show = mc.copy()
    for c in ["E[NPV]", "median[NPV]"]: show[c] = show[c].map(lambda v: f"{v:,.0f}")
    for c in ["P(NPV<0)", "E[IRR]", "P(IRR<r)"]: show[c] = show[c].map(lambda v: f"{v:.3f}")
    print(show.to_string(index=False))

    # 月次 P(NPV<0)
    pnpv = []
    for K in range(1, HORIZON_M + 1):
        npvs, _ = simulate(res, fc, q, Phi, buy_price, K)
        pnpv.append(np.mean(npvs < 0))
    tv["P(NPV<0)"] = pnpv

    # 出力CSV
    tv.to_csv("monthly_tv.csv", index=False)
    fc_tbl = pd.DataFrame({"date": fc["future"], "target_median": np.exp(q + fc["mean"]),
                           "target_expected": tv["expected"].values,
                           "lower95": np.exp(q + fc["mean"] - 1.96 * np.sqrt(fc["var"])),
                           "upper95": np.exp(q + fc["mean"] + 1.96 * np.sqrt(fc["var"]))})
    fc_tbl.to_csv("target_price_forecast.csv", index=False)

    make_plots(res, fc, tv, mc, q, size_cm)
    print("\n[done] 図: kusama_valuation.png / kusama_rp_prices.png,  "
          "CSV: monthly_tv.csv / target_price_forecast.csv")
    print(f"[結論] 推奨: {st['decision_now']} ／ 売るなら {tv.loc[k_star-1,'date'].date()} 付近 "
          f"(割引後純TV最大, k*={k_star}ヶ月先)")


def make_plots(res, fc, tv, mc, q, size_cm):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    ax[0, 0].plot(tv["date"], tv["median"], "-", color="C0", label="Median TV")
    ax[0, 0].plot(tv["date"], tv["expected"], "-", color="C1", label="Expected TV (lognormal)")
    ax[0, 0].plot(tv["date"], tv["net_TV"], "-", color="C2", label="Net TV (fee·Φ)")
    ax[0, 0].set_title("(1) Monthly TV of target work"); ax[0, 0].set_ylabel("JPY")
    ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3)

    kmax = tv["net_TV_disc"].idxmax()
    ax[0, 1].plot(tv["date"], tv["net_TV_disc"], "-", color="C3")
    ax[0, 1].axvline(tv.loc[kmax, "date"], color="k", ls="--", lw=0.8,
                     label=f"sell {tv.loc[kmax,'date'].date()}")
    ax[0, 1].set_title("(2) Discounted net TV -> best sell month")
    ax[0, 1].set_ylabel("JPY"); ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=0.3)

    ax[1, 0].plot(tv["date"], tv["P(NPV<0)"], "-", color="C4")
    ax[1, 0].axhline(0.5, color="gray", ls="--", lw=0.8)
    ax[1, 0].set_title("(3) Monthly P(NPV<0)"); ax[1, 0].set_ylim(0, 1); ax[1, 0].grid(alpha=0.3)

    axa = ax[1, 1]; axb = axa.twinx()
    axa.bar(mc["year"], mc["E[NPV]"], color="C0", alpha=0.6)
    axb.plot(mc["year"], mc["P(IRR<r)"], "m^-")
    axa.axhline(0, color="k", lw=0.8)
    axa.set_title("(4) NPV & P(IRR<r) by year"); axa.set_xlabel("hold years")
    axa.set_ylabel("E[NPV]"); axb.set_ylabel("P(IRR<r)"); axa.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("kusama_valuation.png", dpi=130)

    # 価格の履歴 + 対象作品の月次予測
    figp, axp = plt.subplots(figsize=(15, 7))
    sold = res["dsold"]
    axp.scatter(sold["date"], np.exp(sold["logP"]), s=14, alpha=0.25,
                color="C0", label="Observed RP (sold)")
    med = np.exp(q + fc["mean"])
    lo = np.exp(q + fc["mean"] - 1.96 * np.sqrt(fc["var"]))
    hi = np.exp(q + fc["mean"] + 1.96 * np.sqrt(fc["var"]))
    axp.plot(fc["future"], med, "s--", color="C3", ms=3, label="Target median forecast")
    axp.fill_between(fc["future"], lo, hi, color="C3", alpha=0.2, label="95% interval")
    axp.set_title(f"RP history & target-work monthly forecast (size {size_cm:.0f} cm)")
    axp.set_xlabel("date"); axp.set_ylabel("JPY"); axp.set_yscale("log")
    axp.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axp.legend(fontsize=8); axp.grid(alpha=0.3)
    figp.tight_layout(); figp.savefig("kusama_rp_prices.png", dpi=150)


if __name__ == "__main__":
    main()