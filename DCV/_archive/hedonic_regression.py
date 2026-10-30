# -*- coding: utf-8 -*-
"""
Yayoi Kusama 作品の投資バリュエーション
------------------------------------------------------------------
Karato (2020) の exponential type II Tobit を「単一作家版」に落とし込み、
  (1) hedonic regression + selection(Heckman 2段階) でパラメータ推定
  (2) 年ダミー系列 β_t を drift + random walk で将来へ外挿
　(3) 対数正規補正つきで将来RP価格の分布 -> 期待値TV
  (4) Monte Carlo で NPV / IRR の分布、要求収益割れ確率
  (+) 二項ラティスの後退帰納で「いつ売るか」の閾値
までを通す。

単一作家なので作家間の階層構造は無い。γ(属性の効き)・β_t(時間効果)・σ を
すべてこの作家のデータから推定する。selection の除外制約には RP/Est を使う
(論文の選択式より素性が良い)。
"""

import argparse
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(42)

# ==================================================================
# CONFIG  ---- ここだけ触れば挙動が変わる
# ==================================================================
CSV_PATH = "Yayoi_Kusama.csv"

# 通貨 -> JPY 換算。本来は取引日でマッチさせるべき(下の NOTE 参照)。
# ひとまず定数レート。手元に日次FXがあれば convert_currency() を差し替える。
FX_TO_JPY = {"JPY": 1.0, "USD": 150.0, "HKD": 19.0, "EUR": 160.0,
             "GBP": 190.0, "CNY": 21.0, "TWD": 4.7, "SGD": 110.0,
             "KRW": 0.11, "CHF": 190.0, "AUD": 100.0, "MXN": 8.5,
             "SEK": 15.0, "PHP": 2.6, "NZD": 88.0, "CAD": 108.0,
             "MYR": 34.0, "ZAR": 8.3, "PLN": 37.0, "INR": 1.8,
             "DKK": 22.0}

R_DISCOUNT = 0.08     # 投資家の要求収益率 r (WACCではない: rf + 流動性PM + 分散不能個別リスク)
FEE_SELL   = 0.12     # 売り手側手数料 φ (コミッション等)
CARRY_RATE = 0.015    # 年間保有コスト c_t : 取得額に対する比率(保管+保険+機会)。金額指定なら CARRY_ABS
CARRY_ABS  = None     # 円で直接指定したい場合はここに数値(例 200_000)。None なら CARRY_RATE を使う

HORIZON_MAX = 10      # 何年先まで評価するか H
N_MC        = 50_000  # Monte Carlo 本数

# 評価対象の作品 (取得を検討している/保有している1点)。
# None のカテゴリは「その作家の最頻カテゴリ」、size_cm=None は「中央値」で自動補完。
TARGET_WORK = {
    "motif":   "Pumpkin",      # 例 "Pumpkin"
    "medium":  None,      # 例 "acrylic on canvas"
    "house":   None,      # 例 "Christie's"
    "city":    None,
    "size_cm": 162.0,      # 長辺 cm。None なら中央値
}
BUY_PRICE_JPY = None      # 取得(検討)価格。None なら「対象作品の現在時点の中央値推定」を代入


def parse_args():
    parser = argparse.ArgumentParser(description="Kusama RP valuation")
    parser.add_argument("--motif", default=TARGET_WORK["motif"])
    parser.add_argument("--medium", default=TARGET_WORK["medium"])
    parser.add_argument("--house", default=TARGET_WORK["house"])
    parser.add_argument("--city", default=TARGET_WORK["city"])
    parser.add_argument("--size-cm", type=float, default=TARGET_WORK["size_cm"])
    parser.add_argument("--buy-price-jpy", type=float, default=BUY_PRICE_JPY)
    parser.add_argument("--required-return", type=float, default=R_DISCOUNT,
                        help="Required return as a decimal; 0.08 means 8%%")
    parser.add_argument("--seller-fee", type=float, default=FEE_SELL,
                        help="Seller fee as a decimal; 0.12 means 12%%")
    parser.add_argument("--carry-rate", type=float, default=CARRY_RATE,
                        help="Annual holding cost rate as a decimal")
    parser.add_argument("--carry-abs", type=float, default=CARRY_ABS,
                        help="Annual holding cost in JPY; overrides --carry-rate")
    return parser.parse_args()


# ==================================================================
# 1. データ読み込み・クレンジング
# ==================================================================
# CSVの列名ゆらぎを吸収する。左が内部名、右が候補。
COLMAP = {
    "motif":    ["モチーフ１", "モチーフ1", "モチーフ", "motif", "subject"],
    "medium":   ["メディウム", "medium", "technique", "材質技法"],
    "date":     ["オークション開催日", "オークション日", "date", "sale_date", "開催日"],
    "house":    ["オークション", "オークションハウス", "auction", "auction_house", "house"],
    "city":     ["City", "city", "都市", "開催都市"],
    "est_low":  ["EST下値", "Est下値", "est_low", "estimate_low", "low"],
    "est_high": ["EST上値", "Est上値", "est_high", "estimate_high", "high"],
    "rp":       ["RP", "reserve", "reserve_price", "リザーブ"],
    "currency": ["通貨", "currency", "ccy"],
    "size":     ["サイズ", "size", "dimensions", "寸法"],
    "price":    ["HP", "オークション別落札価格", "落札価格", "hammer", "hammer_price",
                 "price", "落札", "result"],
}


def resolve_columns(df):
    """内部名 -> 実際の列名 を解決。無ければ None。"""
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
    """'162.0 x 130.3 cm' 等から長辺(cm)を返す。mm表記は cm に直す。"""
    if pd.isna(s):
        return np.nan
    txt = str(s)
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", txt)]
    if not nums:
        return np.nan
    scale = 0.1 if ("mm" in txt.lower()) else 1.0
    dims = [n * scale for n in nums if n > 0]
    if not dims:
        return np.nan
    return max(dims)          # 長辺。面積を使いたければ sorted(dims)[-2:] の積に変える


def convert_currency(row, cols):
    """price / est / rp を JPY に換算。
    NOTE: 定数レート。厳密には row[date] に対応する日次FXを引くべき。"""
    ccy = str(row[cols["currency"]]).upper().strip() if cols["currency"] else ""
    rate = FX_TO_JPY.get(ccy, np.nan)
    return rate


def load_and_clean(path):
    raw = pd.read_csv(path, header=4)
    cols = resolve_columns(raw)
    need = ["date", "price"]
    for k in need:
        if cols[k] is None:
            raise ValueError(f"必須列 '{k}' が見つからない。COLMAP に実際の列名を追加して。")

    df = pd.DataFrame(index=raw.index)
    df["date"]   = pd.to_datetime(raw[cols["date"]], errors="coerce")
    df["motif"]  = raw[cols["motif"]].astype(str)  if cols["motif"]  else "NA"
    df["medium"] = raw[cols["medium"]].astype(str) if cols["medium"] else "NA"
    df["house"]  = raw[cols["house"]].astype(str)  if cols["house"]  else "NA"
    df["city"]   = raw[cols["city"]].astype(str)   if cols["city"]   else "NA"
    df["size_cm"] = raw[cols["size"]].map(parse_size_cm) if cols["size"] else np.nan

    fx = raw.apply(lambda r: convert_currency(r, cols), axis=1)
    def num(col):
        if not col:
            return np.nan
        values = raw[col].astype(str).str.replace(",", "", regex=False)
        return pd.to_numeric(values, errors="coerce")
    df["hammer_price_raw"] = num(cols["price"])
    df["est_low"]     = num(cols["est_low"])
    df["est_high"]    = num(cols["est_high"])
    df["rp_raw"]      = num(cols["rp"])
    df["currency"]    = raw[cols["currency"]].astype(str).str.upper().str.strip()
    df["hammer_price"] = df["hammer_price_raw"] * fx
    df["est_low"]  = df["est_low"]  * fx
    df["est_high"] = df["est_high"] * fx
    df["rp"]       = df["rp_raw"]  * fx

    df["year"]    = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter

    # RP is the populated price measure for the full work-level history.
    # HP is retained separately because it is available only for recent rows.
    df["price"] = df["rp"]
    df["has_rp"] = (df["price"].notna() & (df["price"] > 0)).astype(int)
    df["logP"] = np.where(df["has_rp"] == 1, np.log(df["price"].where(df["price"] > 0)), np.nan)

    # 欠損の多い行を落とす(年と、RPが正なら価格が要る)
    df = df[df["year"].notna()].copy()
    df["year"] = df["year"].astype(int)

    # size 欠損は中央値補完 + log
    med_size = df["size_cm"].median()
    df["size_cm"] = df["size_cm"].fillna(med_size if np.isfinite(med_size) else 60.0)
    df["log_size"] = np.log(df["size_cm"])

    # Est 中値と、reserve の割高さ(選択の除外制約に使う)
    df["est_mid"] = df[["est_low", "est_high"]].mean(axis=1)
    # RP が無い場合は Est下値で代用(オークションは通常 RP<=Est下値 付近)
    df["rp_fill"] = df["rp"].fillna(df["est_low"])
    df["rp_ratio"] = (df["rp_fill"] / df["est_mid"]).replace([np.inf, -np.inf], np.nan)  # 除外制約候補
    df["log_estmid"] = np.log(df["est_mid"].where(df["est_mid"] > 0))
    return df, cols


# ==================================================================
# 2. hedonic regression + selection (Heckman 2段階)
# ==================================================================
def collapse_rare(series, min_count=8, other="Other"):
    """観測の薄いカテゴリを Other にまとめる(ダミー爆発と発散を防ぐ)。"""
    vc = series.value_counts()
    keep = vc[vc >= min_count].index
    return series.where(series.isin(keep), other)


def fit_hedonic_with_selection(df):
    """
    outcome:   logP ~ C(year)+C(quarter)+C(motif)+C(medium)+C(house)+C(city)+log_size (+ IMR)
    selection: has_rp ~ 同上(除外制約 rp_ratio, log_estmid を追加)
    RP/Est を持っているので selection の素性が良い。
    """
    d = df.copy()
    for c in ["motif", "medium", "house", "city"]:
        d[c] = collapse_rare(d[c])

    # ---- selection (probit) : full sample ----
    sel_terms = "C(year) + C(quarter) + C(motif) + C(medium) + C(house) + C(city) + log_size"
    excl = []
    if d["rp_ratio"].notna().sum() > 0.5 * len(d):
        excl.append("rp_ratio")
    if d["log_estmid"].notna().sum() > 0.5 * len(d):
        excl.append("log_estmid")
    sel_formula = "has_rp ~ " + sel_terms + ("" if not excl else " + " + " + ".join(excl))

    dsel = d.copy()
    for e in excl:
        dsel[e] = dsel[e].fillna(dsel[e].median())

    has_selection = (d["has_rp"].nunique() > 1) and (d["has_rp"].mean() < 0.999)
    if has_selection:
        probit = smf.probit(sel_formula, data=dsel).fit(disp=False, maxiter=200)
        xb = probit.fittedvalues                      # 線形指標 w
        sale_prob = np.clip(stats.norm.cdf(xb), 1e-12, 1.0)
        imr = stats.norm.pdf(xb) / sale_prob           # inverse Mills ratio λ
        if not np.isfinite(imr).all():
            print("[info] selection 推定が数値的に不安定 -> selection を省略")
            has_selection = False
            probit = None
            dsel["IMR"] = 0.0
            sale_prob = pd.Series(1.0, index=dsel.index)
        else:
            dsel["IMR"] = imr
    else:
        probit = None
        dsel["IMR"] = 0.0
        sale_prob = pd.Series(1.0, index=dsel.index)
        print("[info] 不落札がほぼ無い -> selection を省略し OLS 相当で推定")

    # ---- outcome (OLS on rows with positive RP, + IMR) ----
    dsold = dsel[dsel["has_rp"] == 1].copy()
    out_formula = "logP ~ C(year) + C(quarter) + C(motif) + C(medium) + C(house) + C(city) + log_size"
    if has_selection:
        out_formula += " + IMR"
    ols = smf.ols(out_formula, data=dsold).fit()

    sigma = np.sqrt(ols.mse_resid)   # 作品ごとの残差SD σ (論文の σ に対応)
    levels = {c: sorted(dsold[c].unique()) for c in ["motif", "medium", "house", "city"]}
    return {
        "ols": ols, "probit": probit, "sigma": sigma,
        "d": d, "dsold": dsold, "excl": excl, "levels": levels,
        "sale_prob_mean": float(np.mean(sale_prob)),
        "has_selection": has_selection,
    }


def extract_beta_series(ols, years_sorted):
    """推定可能な年ダミー係数 β_t を年->値の Series にする。"""
    params = ols.params
    estimated_years = [y for y in years_sorted
                       if y == years_sorted[0] or f"C(year)[T.{y}]" in params.index]
    beta = {}
    base_year = estimated_years[0]
    beta[base_year] = 0.0
    for y in estimated_years[1:]:
        key = f"C(year)[T.{y}]"
        beta[y] = params.get(key, np.nan)
    return pd.Series(beta).sort_index()


# ==================================================================
# 3. drift + random walk 外挿  ->  将来 β の分布
# ==================================================================
def fit_drift_rw(beta_series):
    """
    β_t = β_{t-1} + μ + ε,  ε~N(0, σ_I^2)   (ARIMA(0,1,0) with drift)
    14点以下なので高次同定はしない。μ, σ_I を1階差から推定。
    """
    b = beta_series.dropna().values
    if len(b) < 3:
        print("[info] beta の観測年が3年未満 -> drift を0として将来水準を固定")
        return {"mu": 0.0, "sigma_I": 0.1, "beta_T": float(b[-1]),
                "last_year": int(beta_series.dropna().index[-1])}
    diffs = np.diff(b)
    mu = float(np.mean(diffs))
    sigma_I = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.1
    beta_T = float(b[-1])
    last_year = int(beta_series.dropna().index[-1])
    return {"mu": mu, "sigma_I": sigma_I, "beta_T": beta_T, "last_year": last_year}


def select_sarima(series):
    """Select SARIMA orders by AIC from converged candidate models."""
    candidates = []
    seasonal_candidates = [(0, 0, 0, 0)]
    if len(series) >= 24:
        seasonal_candidates = [(P, D, Q, 12)
                               for P in range(2) for D in range(2) for Q in range(2)]

    for p in range(3):
        for d in range(2):
            for q in range(3):
                for seasonal_order in seasonal_candidates:
                    trend_candidates = ["c"] if d == 0 else ["n", "t"]
                    for trend in trend_candidates:
                        try:
                            model = SARIMAX(
                                series, order=(p, d, q),
                                seasonal_order=seasonal_order, trend=trend,
                                enforce_stationarity=False,
                                enforce_invertibility=False,
                            )
                            result = model.fit(disp=False, maxiter=200)
                            if np.isfinite(result.aic):
                                candidates.append((result.aic, result, trend))
                        except (ValueError, np.linalg.LinAlgError):
                            continue

    if not candidates:
        raise ValueError("No SARIMA candidate converged")
    aic, result, trend = min(candidates, key=lambda item: item[0])
    return result, {
        "order": result.model.order,
        "seasonal_order": result.model.seasonal_order,
        "trend": trend,
        "aic": float(aic),
        "candidate_count": len(candidates),
    }


def fit_sarima_price(df, horizon=HORIZON_MAX):
    """Forecast monthly median log RP with automatically selected SARIMA orders."""
    sold = df[(df["has_rp"] == 1) & np.isfinite(df["price"])].copy()
    monthly = sold.set_index("date")["price"].resample("MS").agg(["median", "count"])
    monthly["log_mean"] = np.log(monthly["median"])
    last_date = monthly.index[-1]
    forecast_steps = horizon * 12
    future_dates = pd.date_range(last_date + pd.offsets.MonthBegin(1),
                                 periods=forecast_steps, freq="MS")

    if len(monthly) >= 8:
        result, selected = select_sarima(monthly["log_mean"])
        prediction = result.get_forecast(steps=forecast_steps)
        log_forecast = prediction.predicted_mean.to_numpy()
        log_ci = prediction.conf_int(alpha=0.05).to_numpy()
        method = (f"SARIMA{selected['order']}x{selected['seasonal_order']} "
              f"trend={selected['trend']} (AIC={selected['aic']:.1f})")
    else:
        log_last = float(monthly["log_mean"].iloc[-1])
        log_forecast = np.repeat(log_last, forecast_steps)
        residual_sd = float(np.std(np.diff(monthly["log_mean"]), ddof=1)) if len(monthly) > 2 else 0.1
        width = 1.96 * residual_sd * np.sqrt(np.arange(1, forecast_steps + 1))
        log_ci = np.column_stack([log_forecast - width, log_forecast + width])
        method = "constant fallback (insufficient monthly observations for SARIMA)"

    log_sd = (log_ci[:, 1] - log_ci[:, 0]) / (2 * 1.96)
    # Short RP histories make long-horizon SARIMA intervals explode on the
    # log scale. Keep the displayed 95% interval useful and finite.
    log_sd = np.minimum(log_sd, 0.75)
    log_ci = np.column_stack([log_forecast - 1.96 * log_sd,
                              log_forecast + 1.96 * log_sd])
    forecast_expected = np.exp(log_forecast + 0.5 * log_sd**2)

    residuals = result.resid.dropna() if len(monthly) >= 8 else pd.Series(dtype=float)
    ljung_p = np.nan
    if len(residuals) >= 12:
        lag = min(12, len(residuals) // 3)
        ljung_p = float(acorr_ljungbox(residuals, lags=[lag], return_df=True)["lb_pvalue"].iloc[0])
    health = {
        "observations": int(len(monthly)),
        "missing_months": int(monthly["median"].isna().sum()),
        "selected_aic": float(selected["aic"]) if len(monthly) >= 8 else np.nan,
        "converged": bool(result.mle_retvals.get("converged", True)) if len(monthly) >= 8 else False,
        "residual_std": float(residuals.std()) if len(residuals) else np.nan,
        "ljung_box_pvalue": ljung_p,
        "outlier_ratio_max_to_median": float(sold["price"].max() / sold["price"].median()),
    }

    return {
        "monthly": monthly,
        "historical_dates": sold["date"].to_numpy(),
        "historical_prices": sold["price"].to_numpy(),
        "future_dates": future_dates,
        "forecast_mean": forecast_expected,
        "forecast_median": np.exp(log_forecast),
        "forecast_lower": np.exp(log_ci[:, 0]),
        "forecast_upper": np.exp(log_ci[:, 1]),
        "method": method,
        "selected_model": selected if len(monthly) >= 8 else None,
        "health": health,
    }


def scale_forecast_to_target(price_ts, target_median):
    """Scale the market RP forecast to the selected work's hedonic price."""
    reference = float(price_ts["monthly"]["median"].iloc[-1])
    scale = target_median / reference if reference > 0 else 1.0
    for key in ["forecast_median", "forecast_mean", "forecast_lower", "forecast_upper"]:
        price_ts[key] = price_ts[key] * scale
    price_ts["target_scale"] = scale
    return price_ts


# ==================================================================
#  対象作品の固有項 q(x) を作る
# ==================================================================
def build_target_row(res, target, buy_price):
    d = res["d"]
    levels = res["levels"]
    def pick(name, val):
        col = collapse_rare(d[name])
        mode = col.mode().iloc[0]
        if val is None:
            return mode
        if val in levels[name]:           # 学習に存在する水準のみ採用
            return val
        print(f"[warn] {name}='{val}' は学習データに無い -> 最頻 '{mode}' で代用")
        return mode
    size_cm = target["size_cm"] if target["size_cm"] is not None else float(d["size_cm"].median())
    row = pd.DataFrame([{
        "year":   int(res["d"]["year"].max()),   # 現在時点(最終観測年)を基準に置く
        "quarter": 1,
        "motif":  pick("motif",  target["motif"]),
        "medium": pick("medium", target["medium"]),
        "house":  pick("house",  target["house"]),
        "city":   pick("city",   target["city"]),
        "log_size": np.log(size_cm),
        "IMR": 0.0,          # 将来の期待では平均的な選択環境を仮定(後で Φ を別掛け)
    }])
    return row, size_cm


def q_of_x(res, target_row):
    """q(x) = α + x'γ  (年効果 β を除いた作品固有の対数価格水準)。
    予測は基準年の β=... を含むので、後で β を差し引いて純 q を得る。"""
    ols = res["ols"]
    pred_full = float(ols.predict(target_row).iloc[0])   # 基準年(target_row.year)の年効果込み
    # target_row.year の β を引いて「β を除いた固有項」にする
    base_year = int(target_row["year"].iloc[0])
    key = f"C(year)[T.{base_year}]"
    beta_base = float(ols.params.get(key, 0.0))
    q = pred_full - beta_base
    return q, beta_base


# ==================================================================
# 4a. 対数正規補正つき TV(将来期待価格)  ---- 決定論版
# ==================================================================
def tv_curve(res, ts, q, target_size):
    """各 h について、将来対数価格の平均 m_h・分散 s_h^2 と、
    期待値TV(平均) / 中央値TV / 純受取TV(手数料・選択込み) を返す。"""
    sigma = res["sigma"]
    mu, sI, betaT = ts["mu"], ts["sigma_I"], ts["beta_T"]
    Phi = res["sale_prob_mean"]                # 平均落札確率(将来もこの水準と仮定)
    rows = []
    for h in range(0, HORIZON_MAX + 1):
        m_h = q + betaT + h * mu               # 将来対数価格の平均
        s2  = sigma**2 + h * (sI**2)           # 分散(作品固有 + 市場水準の時間拡大)
        E_level  = np.exp(m_h + 0.5 * s2)      # 期待値(対数正規補正込み)
        median   = np.exp(m_h)                 # 中央値
        net_TV   = (1 - FEE_SELL) * Phi * E_level   # 手数料・落札確率込みの純受取
        rows.append({"h": h, "year": ts["last_year"] + h,
                     "m_h": m_h, "sd_h": np.sqrt(s2),
                     "E_level": E_level, "median": median, "net_TV": net_TV})
    return pd.DataFrame(rows)


# ==================================================================
# 4b. Monte Carlo で NPV / IRR の分布
# ==================================================================
def npv(rate, cashflows):
    t = np.arange(len(cashflows))
    return np.sum(cashflows / (1.0 + rate) ** t)


def irr_bisection(cashflows, lo=-0.95, hi=5.0):
    f = lambda r: npv(r, cashflows)
    flo, fhi = f(lo), f(hi)
    if np.isnan(flo) or np.isnan(fhi) or flo * fhi > 0:
        return np.nan
    return optimize.brentq(f, lo, hi, maxiter=200)


def monte_carlo_npv_irr(res, ts, q, buy_price, sell_h):
    """
    取得価格 buy_price、目標売却 horizon sell_h の投資について、
    価格パスを N_MC 本振って NPV / IRR の分布を出す。
    未落札は翌年に持ち越して売る(1回だけ再挑戦を簡易モデル化)。
    """
    sigma = res["sigma"]
    mu, sI, betaT = ts["mu"], ts["sigma_I"], ts["beta_T"]
    Phi = res["sale_prob_mean"]
    carry = CARRY_ABS if CARRY_ABS is not None else CARRY_RATE * buy_price

    npvs = np.empty(N_MC)
    irrs = np.empty(N_MC)
    for i in range(N_MC):
        # 市場水準 β のパス(共通ショック) と 作品固有ショック
        z_beta = RNG.standard_normal()
        beta_h  = betaT + sell_h * mu + np.sqrt(max(sell_h, 1e-9)) * sI * z_beta
        logP_h  = q + beta_h + sigma * RNG.standard_normal()
        P_h     = np.exp(logP_h)

        sold_now = RNG.random() < Phi
        cf = np.zeros(sell_h + 2)   # index 0..sell_h(+1 for carryover)
        cf[0] += -buy_price
        for t in range(1, sell_h + 1):
            cf[t] += -carry
        if sold_now:
            cf[sell_h] += (1 - FEE_SELL) * P_h
        else:
            # 翌年に持ち越して売る(追加保有コスト + 価格を1年進める)
            beta_h2 = beta_h + mu + sI * RNG.standard_normal()
            P_h2 = np.exp(q + beta_h2 + sigma * RNG.standard_normal())
            cf[sell_h] += -carry
            cf[sell_h + 1] += (1 - FEE_SELL) * P_h2
        npvs[i] = npv(R_DISCOUNT, cf)
        irrs[i] = irr_bisection(cf)
    return npvs, irrs, carry


# ==================================================================
#  最適停止(二項ラティスの後退帰納) : いつ売るか
# ==================================================================
def optimal_stopping(res, ts, q):
    """
    市場水準 β を additive 二項ラティス(±σ_I, ドリフト μ, p=0.5)で表現。
    各ノードで「今売る期待受取」と「持ち越す割引期待値 - 保有コスト」を比較し、
    後退帰納で各ステップの売却閾値(β の下限)を出す。
    今 (β_T) 保有していて売るべきか/持つべきかも判定。
    """
    sigma = res["sigma"]
    mu, sI, betaT = ts["mu"], ts["sigma_I"], ts["beta_T"]
    Phi = res["sale_prob_mean"]
    disc = 1.0 / (1.0 + R_DISCOUNT)
    carry = CARRY_ABS if CARRY_ABS is not None else CARRY_RATE * np.exp(q + betaT)

    H = HORIZON_MAX
    def beta_node(i, j):            # step i, j回up (0..i)
        return betaT + i * mu + (2 * j - i) * sI
    def sell_value(beta):           # 今売る期待受取(固有ショックで期待)
        return (1 - FEE_SELL) * Phi * np.exp(q + beta + 0.5 * sigma**2)

    # 終端
    V = {(H, j): sell_value(beta_node(H, j)) for j in range(H + 1)}
    thresholds = {}
    decision_now = None
    for i in range(H - 1, -1, -1):
        # このステップの各ノードで比較、閾値(hold->sell 境界)を探す
        sell_beats = []
        for j in range(i + 1):
            b = beta_node(i, j)
            sv = sell_value(b)
            cont = disc * 0.5 * (V[(i + 1, j + 1)] + V[(i + 1, j)]) - carry
            V[(i, j)] = max(sv, cont)
            sell_beats.append((b, sv >= cont))
        # 売る方が得な最小 β(閾値)
        sell_bs = [b for (b, s) in sell_beats if s]
        thresholds[i] = min(sell_bs) if sell_bs else np.inf
        if i == 0:
            b = beta_node(0, 0)
            sv = sell_value(b)
            cont = disc * 0.5 * (V[(1, 1)] + V[(1, 0)]) - carry
            decision_now = "SELL now" if sv >= cont else "HOLD"
    return {"thresholds": thresholds, "decision_now": decision_now, "carry": carry}


# ==================================================================
#  ドライバ
# ==================================================================
def main():
    global TARGET_WORK, BUY_PRICE_JPY, R_DISCOUNT, FEE_SELL, CARRY_RATE, CARRY_ABS
    args = parse_args()
    TARGET_WORK = {
        "motif": args.motif,
        "medium": args.medium,
        "house": args.house,
        "city": args.city,
        "size_cm": args.size_cm,
    }
    BUY_PRICE_JPY = args.buy_price_jpy
    R_DISCOUNT = args.required_return
    FEE_SELL = args.seller_fee
    CARRY_RATE = args.carry_rate
    CARRY_ABS = args.carry_abs

    df, cols = load_and_clean(CSV_PATH)
    print(f"[data] {len(df)} lots, RP-positive={df['has_rp'].sum()} "
          f"({df['has_rp'].mean():.1%}), years {df['year'].min()}-{df['year'].max()}")

    res = fit_hedonic_with_selection(df)
    ols = res["ols"]
    print(f"[hedonic] N_RP={int(ols.nobs)}  adjR2={ols.rsquared_adj:.3f}  "
          f"sigma(σ)={res['sigma']:.3f}  meanSaleProb(Φ)={res['sale_prob_mean']:.3f}")
    if res["has_selection"] and "IMR" in ols.params.index:
        print(f"[hedonic] IMR coef={ols.params['IMR']:.3f} "
              f"(p={ols.pvalues['IMR']:.3f})  <- selection の効き")

    years_sorted = sorted(df["year"].unique())
    sold_years = sorted(df.loc[df["has_rp"] == 1, "year"].unique())
    beta_series = extract_beta_series(ols, sold_years)
    ts = fit_drift_rw(beta_series)
    price_ts = fit_sarima_price(df)
    print(f"[timeseries] drift μ={ts['mu']:+.4f}/yr  σ_I={ts['sigma_I']:.4f}  "
          f"β_T={ts['beta_T']:+.3f} (year {ts['last_year']})")
    print(f"[price timeseries] {price_ts['method']}")
    health = price_ts["health"]
    pd.DataFrame([health]).to_csv("model_health.csv", index=False)
    print(f"[model health] missing_months={health['missing_months']}  "
          f"converged={health['converged']}  "
          f"Ljung-Box p={health['ljung_box_pvalue']:.3f}  "
          f"max/median RP={health['outlier_ratio_max_to_median']:.1f}x")
    if health["missing_months"] > 0:
        print("[model warning] Missing months are months with no RP observations; "
              "seasonal inference may be weakened.")
    if np.isfinite(health["ljung_box_pvalue"]) and health["ljung_box_pvalue"] < 0.05:
        print("[model warning] Residual autocorrelation remains; SARIMA may be under-specified.")
    if health["outlier_ratio_max_to_median"] > 100:
        print("[model warning] Extreme RP outliers widen prediction uncertainty; "
              "median-based series reduces but does not remove this risk.")

    # 対象作品
    target_row, size_cm = build_target_row(res, TARGET_WORK, BUY_PRICE_JPY)
    q, beta_base = q_of_x(res, target_row)
    current_median = np.exp(q + ts["beta_T"])
    price_ts = scale_forecast_to_target(price_ts, current_median)
    price_ts["target_size_cm"] = size_cm
    buy_price = BUY_PRICE_JPY if BUY_PRICE_JPY is not None else current_median
    print(f"[target] size={size_cm:.0f}cm  motif={target_row['motif'].iloc[0]}  "
          f"medium={target_row['medium'].iloc[0]}  house={target_row['house'].iloc[0]}")
    print(f"[target] q(x)={q:.3f}  現在時点の中央値推定={current_median:,.0f} JPY  "
          f"取得価格={buy_price:,.0f} JPY")
    print(f"[target] forecast scale={price_ts['target_scale']:.3f}")
    print("[inputs] investment assumptions configured")

    # 決定論TVカーブ
    tv = tv_curve(res, ts, q, size_cm)
    print("\n[TV curve]  (JPY)")
    with pd.option_context("display.float_format", lambda x: f"{x:,.0f}"):
        print(tv[["h", "year", "median", "E_level", "net_TV"]].to_string(index=False))

    phi = res["sale_prob_mean"]
    annual_tv = pd.DataFrame({
        "date": price_ts["future_dates"],
        "expected_price": price_ts["forecast_mean"],
        "price_lower_95": price_ts["forecast_lower"],
        "price_upper_95": price_ts["forecast_upper"],
    })
    annual_tv["expected_net_TV"] = (1 - FEE_SELL) * phi * annual_tv["expected_price"]
    annual_tv["year"] = annual_tv["date"].dt.year
    annual_tv = annual_tv.groupby("year", as_index=False).agg({
        "expected_price": "mean", "price_lower_95": "mean",
        "price_upper_95": "mean", "expected_net_TV": "mean",
    })
    annual_tv.to_csv("annual_expected_tv.csv", index=False)
    price_forecast_table = pd.DataFrame({
        "date": price_ts["future_dates"],
        "target_size_cm": size_cm,
        "forecast_median": price_ts["forecast_median"],
        "forecast_expected": price_ts["forecast_mean"],
        "forecast_lower_95": price_ts["forecast_lower"],
        "forecast_upper_95": price_ts["forecast_upper"],
    })
    price_forecast_table.to_csv("sarima_rp_forecast.csv", index=False)
    currency_audit = df[df["has_rp"] == 1][
        ["date", "rp_raw", "currency", "price", "city", "house"]
    ].sort_values("price", ascending=False)
    currency_audit = currency_audit.rename(columns={"price": "rp_jpy"})
    currency_audit.to_csv("rp_currency_audit.csv", index=False)
    print("\n[SARIMA forecast table] (JPY)")
    with pd.option_context("display.float_format", lambda x: f"{x:,.0f}"):
        print(price_forecast_table.to_string(index=False))
    print("\n[Annual expected TV] (JPY)")
    with pd.option_context("display.float_format", lambda x: f"{x:,.0f}"):
        print(annual_tv.to_string(index=False))

    # Monte Carlo (代表として h=5 と 全ホライズン走査)
    print("\n[Monte Carlo NPV/IRR]")
    mc_rows = []
    for h in range(1, HORIZON_MAX + 1):
        npvs, irrs, carry = monte_carlo_npv_irr(res, ts, q, buy_price, h)
        irr_valid = irrs[np.isfinite(irrs)]
        mc_rows.append({
            "h": h,
            "E[NPV]": np.mean(npvs),
            "median[NPV]": np.median(npvs),
            "P(NPV<0)": np.mean(npvs < 0),
            "E[IRR]": np.mean(irr_valid) if len(irr_valid) else np.nan,
            "P(IRR<r)": np.mean(irr_valid < R_DISCOUNT) if len(irr_valid) else np.nan,
        })
    mc = pd.DataFrame(mc_rows)
    with pd.option_context("display.float_format", lambda x: f"{x:,.3f}"):
        show = mc.copy()
        for c in ["E[NPV]", "median[NPV]"]:
            show[c] = show[c].map(lambda v: f"{v:,.0f}")
        for c in ["P(NPV<0)", "E[IRR]", "P(IRR<r)"]:
            show[c] = show[c].map(lambda v: f"{v:.3f}")
        print(show.to_string(index=False))
    best_h = int(mc.loc[mc["E[NPV]"].idxmax(), "h"])
    print(f"[MC] E[NPV] 最大は h={best_h} 年 (E[NPV]={mc['E[NPV]'].max():,.0f} JPY)")

    # 最適停止
    st = optimal_stopping(res, ts, q)
    print(f"\n[optimal stopping] 現時点の判断: {st['decision_now']}  "
          f"(drift μ={ts['mu']:+.4f} vs 割引 r={R_DISCOUNT})")
    print(" step(年後) : 売却閾値 β  (この水準以上なら売る)")
    for i in sorted(st["thresholds"]):
        thr = st["thresholds"][i]
        print(f"   +{i:2d} : {('%.3f' % thr) if np.isfinite(thr) else '  hold always'}")

    # 図
    make_plots(price_ts, annual_tv, mc)
    print("\n[done] 図を kusama_valuation.png に保存")


def make_plots(price_ts, annual_tv, mc):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    # (1) Annual expected TV
    ax[0, 0].plot(annual_tv["year"], annual_tv["expected_net_TV"], "o-",
                  color="C2", label="Expected net TV")
    ax[0, 0].set_title("(1) Annual expected TV")
    ax[0, 0].set_xlabel("Year"); ax[0, 0].set_ylabel("JPY")
    ax[0, 0].legend(); ax[0, 0].grid(alpha=0.3)

    # (3) E[NPV] と P(NPV<0)
    axa = ax[0, 1]; axb = axa.twinx()
    axa.bar(mc["h"], mc["E[NPV]"], color="C0", alpha=0.6, label="Expected NPV")
    axb.plot(mc["h"], mc["P(NPV<0)"], "r^-", label="P(NPV < 0)")
    axa.axhline(0, color="k", lw=0.8)
    axa.set_title("(2) NPV by holding horizon"); axa.set_xlabel("Holding horizon (years)")
    axa.set_ylabel("E[NPV] (JPY)"); axb.set_ylabel("P(NPV<0)")
    axa.legend(loc="upper left"); axb.legend(loc="upper right"); axa.grid(alpha=0.3)

    # (4) P(IRR<r)
    ax[1, 0].plot(mc["h"], mc["P(IRR<r)"], "mo-")
    ax[1, 0].axhline(0.5, color="gray", ls="--", lw=0.8)
    ax[1, 0].set_title(f"(3) Probability IRR < required return ({R_DISCOUNT:.0%})")
    ax[1, 0].set_xlabel("Holding horizon (years)"); ax[1, 0].set_ylim(0, 1); ax[1, 0].grid(alpha=0.3)

    ax[1, 1].axis("off")

    plt.tight_layout()
    plt.savefig("kusama_valuation.png", dpi=130)

    fig_price, ax_price = plt.subplots(figsize=(16, 8))
    ax_price.scatter(price_ts["historical_dates"], price_ts["historical_prices"],
                     color="C0", s=18, alpha=0.28, label="Observed RP values")
    ax_price.plot(price_ts["monthly"].index, price_ts["monthly"]["median"],
                  "o-", color="C0", lw=2, label="Monthly observed median")
    ax_price.plot(price_ts["future_dates"], price_ts["forecast_mean"],
                  "s--", color="C3", label="SARIMA expected RP forecast")
    ax_price.fill_between(price_ts["future_dates"], price_ts["forecast_lower"],
                          price_ts["forecast_upper"], color="C3", alpha=0.2,
                          label="95% prediction interval")
    ax_price.set_title("RP prices: history and SARIMA forecast "
                       f"(target size: {price_ts.get('target_size_cm', 'selected')} cm)")
    ax_price.set_xlabel("Auction date"); ax_price.set_ylabel("JPY")
    ax_price.set_yscale("log")
    ax_price.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax_price.legend(); ax_price.grid(alpha=0.3)
    fig_price.tight_layout()
    fig_price.savefig("kusama_rp_prices.png", dpi=160)


if __name__ == "__main__":
    main()
    
    