# -*- coding: utf-8 -*-
"""
現代アート : Tier(潜在状態)レジーム・スイッチング型の価格・TV・売却時刻
------------------------------------------------------------------------------
発想: 作家が属す「ハウスTier」を潜在状態 s とし、状態が価格分布を切り替える。
  logP | (x, tier=s) ~ N(α_s + x'γ, σ_s²)          … Tier固定効果ヘドニック
  π_{T+k} = π_T Q^k                                  … Tier遷移(Markov)
  E[P_{T+k}|x] = Σ_s π_{T+k}(s) · exp(α_s + x'γ + ½σ_s²)   … 対数正規の混合

入力できるのは作品属性(モチーフ・メディアム・サイズ・作品数)だけ。
価格を最も動かす「どのハウスか」は α_s(Tier水準)が吸うので、γ は Tier内プレミアムとして意味を持つ。
将来は「作家がTierを登る確率 Q」で価格帯が上がっていく、という動学に置き換える。

必要データ: 複数作家のパネル(作家列つき取引台帳)。Q は全作家の年次遷移をプールして推定する
(単一作家では遷移が数個しか無く Q が出せない)。

パイプライン:
  (1) ハウス -> Tier 写像(外部ランキング TIER_MAP、無ければハウス平均価格でクラスタ)
  (2) Tier固定効果ヘドニック: logP ~ C(tier)+属性 、Tier別 σ_s, 落札率 Φ_s
  (3) 作家×年 -> Tier のパネル -> 全作家プール+Dirichlet縮約で遷移行列 Q
  (4) 対象作家の現在Tier分布 π_T -> π_{T+k}=π_T Q^{k/12} で月次
  (5) 混合分布TV(期待値・帯) を月次、割引後純TVで売却月 k*
  (6) Tierベース最適停止(後退帰納)
  (7) 妥当性チェック: 前期Tierが前期価格を超えて次期価格を予測するか
"""

import argparse, re, warnings
import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.linalg import fractional_matrix_power, eig
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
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
FX_TO_JPY = {"JPY": 1.0, "USD": 150.0, "EUR": 162.0, "HKD": 19.2,
             "CAD": 108.0, "KRW": 0.11, "GBP": 190.0, "CNY": 21.0}

# Tier 定義。外部ランキングがあれば house->tier(整数, 大きいほど上位) を直接指定。
# None ならハウスの平均 log 価格で N_TIERS 段にクラスタ(循環に注意。下の警告参照)。
TIER_MAP = None
N_TIERS  = 4

# 作家×年 の Tier を、その年に扱った複数ハウスの "max"(ロースター天井) か "mode"(最頻) で決める
TIER_PER_YEAR = "max"
DIRICHLET_ALPHA = 1.0            # 遷移行列の縮約(擬似カウント)

R_DISCOUNT = 0.08
FEE_SELL   = 0.12
CARRY_RATE = 0.015
CARRY_ABS  = None
HORIZON_YEARS = 10
HORIZON_M = HORIZON_YEARS * 12
N_MC = 20_000

TARGET_ARTIST = "Artist_005"     # 評価対象の作家(データ内)。None で最頻中位Tier作家を自動選択
TARGET_START_TIER = None         # 対象作家が台帳に無い/上書きしたい時に現在Tierを直接指定(1..S)
TARGET_WORK = {"motif": "Pumpkin", "medium": "acrylic on canvas",
               "size_cm": 130.0, "work_count": 1}
BUY_PRICE_JPY = None


def parse_args():
    p = argparse.ArgumentParser(description="Tier regime-switching art valuation")
    p.add_argument("--artist", default=TARGET_ARTIST)
    p.add_argument("--start-tier", type=int, default=TARGET_START_TIER)
    p.add_argument("--motif", default=TARGET_WORK["motif"])
    p.add_argument("--medium", default=TARGET_WORK["medium"])
    p.add_argument("--size-cm", type=float, default=TARGET_WORK["size_cm"])
    p.add_argument("--work-count", type=float, default=TARGET_WORK["work_count"])
    p.add_argument("--buy-price-jpy", type=float, default=BUY_PRICE_JPY)
    p.add_argument("--n-tiers", type=int, default=N_TIERS)
    p.add_argument("--required-return", type=float, default=R_DISCOUNT)
    p.add_argument("--seller-fee", type=float, default=FEE_SELL)
    p.add_argument("--carry-rate", type=float, default=CARRY_RATE)
    return p.parse_args()


# ==================================================================
# 1. 読み込み
# ==================================================================
COLMAP = {
    "artist":   ["作家", "作家名", "artist", "artist_name"],
    "motif":    ["モチーフ", "motif", "subject"],
    "medium":   ["メディアム", "メディウム", "medium", "technique"],
    "date":     ["開催日", "オークション開催日", "date", "sale_date"],
    "house":    ["オークション", "オークションハウス", "ギャラリー", "auction", "house", "gallery"],
    "city":     ["City", "city", "都市"],
    "est_low":  ["Est下値", "EST下値", "est_low"],
    "est_high": ["Est上値", "EST上値", "est_high"],
    "rp":       ["RP", "落札価格", "realised", "hammer", "HP"],
    "currency": ["通貨", "currency", "ccy"],
    "size":     ["サイズ", "size", "dimensions"],
    "count":    ["作品数", "count", "lot_size", "edition"],
}


def detect_header(path, max_scan=15):
    probe = pd.read_csv(path, header=None, nrows=max_scan, dtype=str)
    keys = {"RP", "作家", "モチーフ", "通貨", "サイズ", "オークション"}
    for i in range(len(probe)):
        cells = set(str(v).strip() for v in probe.iloc[i].tolist())
        if len(cells & keys) >= 2:
            return i
    return 0


def resolve_columns(df):
    lower = {c.lower().strip(): c for c in df.columns}
    out = {}
    for key, cands in COLMAP.items():
        f = None
        for cand in cands:
            if cand in df.columns: f = cand; break
            if cand.lower() in lower: f = lower[cand.lower()]; break
        out[key] = f
    return out


def parse_size_cm(s):
    if pd.isna(s): return np.nan
    txt = str(s); nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", txt)]
    scale = 0.1 if "mm" in txt.lower() else 1.0
    dims = [n*scale for n in nums if n > 0]
    return max(dims) if dims else np.nan


def clean_cat(s):
    s = s.astype(str).str.strip()
    return s.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})


def load_and_clean(path):
    hdr = detect_header(path)
    raw = pd.read_csv(path, header=hdr)
    raw.columns = [str(c).strip() for c in raw.columns]
    cols = resolve_columns(raw)
    for k in ["artist", "date", "house", "rp"]:
        if cols[k] is None:
            raise ValueError(f"必須列 '{k}' が無い(複数作家パネルが必要)。COLMAP を確認。")

    d = pd.DataFrame(index=raw.index)
    d["artist"] = clean_cat(raw[cols["artist"]])
    d["motif"]  = clean_cat(raw[cols["motif"]])  if cols["motif"]  else "Unknown"
    d["medium"] = clean_cat(raw[cols["medium"]]) if cols["medium"] else "Unknown"
    d["house"]  = clean_cat(raw[cols["house"]])
    d["date"]   = pd.to_datetime(raw[cols["date"]], errors="coerce")
    d["size_cm"] = raw[cols["size"]].map(parse_size_cm) if cols["size"] else np.nan
    d["currency"] = (raw[cols["currency"]].astype(str).str.upper().str.strip()
                     if cols["currency"] else "JPY")

    def num(c):
        if not c: return pd.Series(np.nan, index=raw.index)
        v = raw[c].astype(str).str.replace(",", "", regex=False).str.strip()
        return pd.to_numeric(v, errors="coerce")

    fx = d["currency"].map(FX_TO_JPY)
    d["count"] = num(cols["count"]).fillna(1.0).replace(0, 1.0) if cols["count"] else 1.0
    d["rp_jpy"] = num(cols["rp"]) * fx
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()

    d["sold"] = (d["rp_jpy"].notna() & (d["rp_jpy"] > 0)).astype(int)
    d["logP"] = np.where(d["sold"] == 1, np.log(d["rp_jpy"].where(d["rp_jpy"] > 0)), np.nan)
    d = d[d["date"].notna() & fx.notna()].copy()
    d["year"] = d["year"].astype(int)
    med = d["size_cm"].median()
    d["size_cm"] = d["size_cm"].fillna(med if np.isfinite(med) else 60.0)
    d["log_size"] = np.log(d["size_cm"]); d["log_count"] = np.log(d["count"])
    return d, cols


# ==================================================================
# 2. ハウス -> Tier
# ==================================================================
def build_tier_map(d, tier_map, n_tiers):
    if tier_map:
        s = pd.Series(tier_map)
        print(f"[tier] 外部 TIER_MAP を使用: {dict(sorted(tier_map.items(), key=lambda kv: kv[1]))}")
        return {h: int(tier_map.get(h, 1)) for h in d["house"].unique()}, len(set(tier_map.values()))
    # ハウス平均 log 価格で KMeans -> 価格順に Tier 番号を振る(循環に注意)
    hp = d[d["sold"] == 1].groupby("house")["logP"].mean()
    houses = hp.index.to_numpy()
    k = min(n_tiers, len(houses))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(hp.to_numpy().reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel())          # 低->高
    remap = {old: new + 1 for new, old in enumerate(order)}  # 価格順に 1..k
    hmap = {h: remap[c] for h, c in zip(houses, km.labels_)}
    # 未観測(全て非落札)ハウスは最低Tier
    for h in d["house"].unique():
        hmap.setdefault(h, 1)
    print(f"[tier] ハウスを平均価格で {k} 段にクラスタ(外部ランキングが無いため)。")
    print("[warn] Tierを価格で作ると『上位ほど高い』が半ば恒等式になる(循環)。"
          "可能なら外部の取扱高/ロースターで TIER_MAP を与えるのが望ましい。")
    for h, t in sorted(hmap.items(), key=lambda kv: kv[1]):
        print(f"        T{t}: {h}  (mean logP={hp.get(h, float('nan')):.2f})")
    return hmap, k


# ==================================================================
# 3. Tier固定効果ヘドニック
# ==================================================================
def collapse_rare(s, m=8, other="Other"):
    vc = s.value_counts(); keep = vc[vc >= m].index
    return s.where(s.isin(keep), other)


def fit_tier_hedonic(d, S):
    dd = d.copy()
    for c in ["motif", "medium"]:
        dd[c] = collapse_rare(dd[c])
    sold = dd[dd["sold"] == 1].copy()
    formula = "logP ~ C(tier) + C(motif) + C(medium) + log_size + log_count"
    ols = smf.ols(formula, data=sold).fit()
    sold["resid"] = ols.resid
    sigma_s = sold.groupby("tier")["resid"].std(ddof=1)
    sigma_all = float(sold["resid"].std(ddof=1))
    sigma_s = {s: float(sigma_s.get(s, sigma_all)) for s in range(1, S + 1)}
    Phi_s = dd.groupby("tier")["sold"].mean()
    Phi_s = {s: float(Phi_s.get(s, dd["sold"].mean())) for s in range(1, S + 1)}
    levels = {c: sorted(sold[c].unique()) for c in ["motif", "medium"]}
    return {"ols": ols, "sigma_s": sigma_s, "Phi_s": Phi_s, "levels": levels,
            "sold": sold, "adjR2": ols.rsquared_adj}


def target_tier_means(res, tgt, S):
    """対象作品 x* を Tier ごとに評価: μ_s = α_s + x*'γ (= 各Tierでの平均 logP)。"""
    lv = res["levels"]
    def pick(name, val):
        if val in lv[name]: return val
        return res["sold"][name].mode().iloc[0]
    row0 = {"motif": pick("motif", tgt["motif"]), "medium": pick("medium", tgt["medium"]),
            "log_size": np.log(tgt["size_cm"]), "log_count": np.log(tgt.get("work_count") or 1.0)}
    mu = {}
    for s in range(1, S + 1):
        r = dict(row0); r["tier"] = s
        mu[s] = float(res["ols"].predict(pd.DataFrame([r])).iloc[0])
    return mu, row0


# ==================================================================
# 4. 作家×年 パネル -> 遷移行列 Q
# ==================================================================
def build_panel_and_Q(d, hmap, S, per_year, alpha):
    d = d.copy()
    d["tier"] = d["house"].map(hmap)
    agg = (d.groupby(["artist", "year"])["tier"]
             .agg("max" if per_year == "max" else lambda x: x.mode().iloc[0])
             .reset_index().sort_values(["artist", "year"]))
    # 連続する「観測年」の遷移(年の飛びは繋げる: 次に観測された年を翌状態とする)
    agg["next"] = agg.groupby("artist")["tier"].shift(-1)
    tr = agg.dropna(subset=["next"]).copy()
    tr["next"] = tr["next"].astype(int)
    Nmat = (pd.crosstab(tr["tier"], tr["next"])
              .reindex(index=range(1, S + 1), columns=range(1, S + 1), fill_value=0)
              .to_numpy().astype(float))
    Q = (Nmat + alpha)
    Q = Q / Q.sum(axis=1, keepdims=True)     # Dirichlet 縮約
    # 定常分布
    w, V = eig(Q.T)
    stat = np.real(V[:, np.argmin(np.abs(w - 1))]); stat = stat / stat.sum()
    p_up = {s: float(Q[s - 1, s:].sum()) for s in range(1, S + 1)}
    return {"panel": agg, "Q": Q, "counts": Nmat, "stationary": stat,
            "p_up": p_up, "n_transitions": int(len(tr)),
            "n_artists": int(agg["artist"].nunique())}


def current_tier_dist(agg, artist, S, start_tier):
    if start_tier is not None:
        pi = np.zeros(S); pi[start_tier - 1] = 1.0; return pi, f"指定 T{start_tier}"
    sub = agg[agg["artist"] == artist]
    if len(sub) == 0:
        pi = np.ones(S) / S; return pi, "作家不在->一様"
    last_tier = int(sub.sort_values("year")["tier"].iloc[-1])
    pi = np.zeros(S); pi[last_tier - 1] = 1.0
    return pi, f"直近 T{last_tier} (year {int(sub['year'].max())})"


# ==================================================================
#  Q^t と π_t
# ==================================================================
def Qpow(Q, t):
    if t == 0:
        return np.eye(Q.shape[0])
    M = np.real(fractional_matrix_power(Q, t))
    M = np.clip(M, 0, None)
    rs = M.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    return M / rs


def pi_at(pi0, Q, t):
    return pi0 @ Qpow(Q, t)


# ==================================================================
# 5. 混合分布 TV(月次) と 価格帯
# ==================================================================
def tv_mixture_monthly(qres, mu_s, sigma_s, Phi_s, pi0, S):
    Q = qres["Q"]
    E_s = np.array([np.exp(mu_s[s] + 0.5 * sigma_s[s] ** 2) for s in range(1, S + 1)])
    med_s = np.array([np.exp(mu_s[s]) for s in range(1, S + 1)])
    net_s = np.array([(1 - FEE_SELL) * Phi_s[s] * E_s[s - 1] for s in range(1, S + 1)])
    rows = []
    B = 4000
    for k in range(1, HORIZON_M + 1):
        pk = pi_at(pi0, Q, k / 12.0)
        E_mix = float(pk @ E_s)
        net_mix = float(pk @ net_s)
        # 帯: 混合分布から標本 -> 分位点
        tiers = RNG.choice(np.arange(1, S + 1), size=B, p=pk / pk.sum())
        mus = np.array([mu_s[s] for s in tiers]); sds = np.array([sigma_s[s] for s in tiers])
        samp = np.exp(mus + sds * RNG.standard_normal(B))
        p10, p50, p90 = np.percentile(samp, [10, 50, 90])
        disc = (1 + R_DISCOUNT) ** (k / 12.0)
        rows.append({"k": k, "E_mix": E_mix, "net_mix": net_mix, "net_disc": net_mix / disc,
                     "p10": p10, "p50": p50, "p90": p90,
                     **{f"pi_T{s}": pk[s - 1] for s in range(1, S + 1)}})
    df = pd.DataFrame(rows)
    return df, E_s, med_s, net_s


# ==================================================================
# 6. Tierベース最適停止(年次後退帰納)
# ==================================================================
def optimal_stopping_tier(qres, mu_s, sigma_s, Phi_s, pi0, S):
    Q = qres["Q"]; disc = 1.0 / (1 + R_DISCOUNT)
    sell = np.array([(1 - FEE_SELL) * Phi_s[s] * np.exp(mu_s[s] + 0.5 * sigma_s[s] ** 2)
                     for s in range(1, S + 1)])
    cur_level = float(pi0 @ np.array([np.exp(mu_s[s]) for s in range(1, S + 1)]))
    carry = (CARRY_ABS if CARRY_ABS is not None else CARRY_RATE * cur_level)
    H = HORIZON_YEARS
    V = sell.copy()
    action_now = None
    for y in range(H - 1, -1, -1):
        cont = disc * (Q @ V) - carry
        newV = np.maximum(sell, cont)
        if y == 0:
            action_now = np.where(sell >= cont, "SELL", "HOLD")
        V = newV
    return {"sell_value": sell, "action_now": action_now, "carry": carry, "cur_level": cur_level}


# ==================================================================
# 7. 妥当性チェック: 前期Tierは前期価格を超えて次期価格を説明するか
# ==================================================================
def validity_check(d, hmap, S):
    d = d.copy(); d["tier"] = d["house"].map(hmap)
    ay = (d[d["sold"] == 1].groupby(["artist", "year"])
            .agg(logP=("logP", "mean"), tier=("tier", "max")).reset_index()
            .sort_values(["artist", "year"]))
    ay["logP_next"] = ay.groupby("artist")["logP"].shift(-1)
    ay["tier_prev"] = ay["tier"]
    reg = ay.dropna(subset=["logP_next"]).copy()
    if len(reg) < 30 or reg["tier_prev"].nunique() < 2:
        return None
    m_price = smf.ols("logP_next ~ logP", data=reg).fit()
    m_both = smf.ols("logP_next ~ logP + C(tier_prev)", data=reg).fit()
    ft = m_both.compare_f_test(m_price)   # (F, p, df)
    return {"r2_price": m_price.rsquared, "r2_both": m_both.rsquared,
            "F": float(ft[0]), "p": float(ft[1]), "n": int(len(reg))}


# ==================================================================
#  NPV/IRR (混合分布, 年マーク)
# ==================================================================
def npv_vec(rate, cf):
    t = np.arange(cf.shape[1]); rate = np.asarray(rate, float)
    disc = (1 + rate) ** t if rate.ndim == 0 else (1 + rate)[:, None] ** t[None, :]
    return (cf / disc).sum(axis=1)


def irr_vec(cf, lo=-0.9, hi=1.0, it=60):
    flo, fhi = npv_vec(lo, cf), npv_vec(hi, cf)
    ok = np.isfinite(flo) & np.isfinite(fhi) & (flo * fhi < 0)
    L = np.full(cf.shape[0], lo); H = np.full(cf.shape[0], hi)
    for _ in range(it):
        M = 0.5 * (L + H); pos = npv_vec(M, cf) > 0
        L = np.where(pos, M, L); H = np.where(pos, H, M)
    r = 0.5 * (L + H); r[~ok] = np.nan
    return r


def simulate_npv(qres, mu_s, sigma_s, Phi_s, pi0, S, buy_price, K):
    Q = qres["Q"]; pk = pi_at(pi0, Q, K / 12.0)
    carry_m = (CARRY_ABS / 12.0) if CARRY_ABS is not None else CARRY_RATE / 12.0 * buy_price
    N = N_MC
    tiers = RNG.choice(np.arange(1, S + 1), size=N, p=pk / pk.sum())
    mus = np.array([mu_s[s] for s in tiers]); sds = np.array([sigma_s[s] for s in tiers])
    P = np.exp(mus + sds * RNG.standard_normal(N))
    phis = np.array([Phi_s[s] for s in tiers])
    sold = RNG.random(N) < phis
    cf = np.zeros((N, K + 2)); cf[:, 0] = -buy_price; cf[:, 1:K + 1] -= carry_m
    cf[np.arange(N), K] += np.where(sold, (1 - FEE_SELL) * P, 0.0)
    # 未落札は翌月に持ち越して売る(同Tier)
    P2 = np.exp(mus + sds * RNG.standard_normal(N))
    cf[~sold, K] -= carry_m; cf[~sold, K + 1] += (1 - FEE_SELL) * P2[~sold]
    r_m = (1 + R_DISCOUNT) ** (1 / 12.0) - 1
    return npv_vec(r_m, cf), cf


# ==================================================================
#  ドライバ
# ==================================================================
def main():
    global R_DISCOUNT, FEE_SELL, CARRY_RATE, N_TIERS, TARGET_ARTIST, TARGET_WORK, BUY_PRICE_JPY
    a = parse_args()
    R_DISCOUNT, FEE_SELL, CARRY_RATE = a.required_return, a.seller_fee, a.carry_rate
    N_TIERS = a.n_tiers; TARGET_ARTIST = a.artist; BUY_PRICE_JPY = a.buy_price_jpy
    TARGET_WORK = {"motif": a.motif, "medium": a.medium,
                   "size_cm": a.size_cm, "work_count": a.work_count}

    d, cols = load_and_clean(CSV_PATH)
    print(f"[data] {len(d)} lots, artists={d['artist'].nunique()}, "
          f"sold={d['sold'].mean():.1%}, {d['year'].min()}-{d['year'].max()}")

    hmap, S = build_tier_map(d, TIER_MAP, N_TIERS)
    d["tier"] = d["house"].map(hmap)

    hed = fit_tier_hedonic(d, S)
    a_levels = [hed["ols"].params.get(f"C(tier)[T.{s}]", 0.0) for s in range(2, S + 1)]
    print(f"[hedonic] N_sold={int(hed['ols'].nobs)}  adjR2={hed['adjR2']:.3f}")
    print(f"[hedonic] Tier水準 α_s(基準T1比): " +
          ", ".join(f"T{s}:{a_levels[s-2]:+.2f}" for s in range(2, S + 1)))
    print(f"[hedonic] σ_s: " + ", ".join(f"T{s}:{hed['sigma_s'][s]:.2f}" for s in range(1, S + 1)))
    print(f"[hedonic] Φ_s(落札率): " + ", ".join(f"T{s}:{hed['Phi_s'][s]:.2f}" for s in range(1, S + 1)))

    qres = build_panel_and_Q(d, hmap, S, TIER_PER_YEAR, DIRICHLET_ALPHA)
    print(f"\n[transition] {qres['n_artists']} artists, {qres['n_transitions']} 年次遷移")
    print("  Q (行=現Tier, 列=翌Tier):")
    for s in range(1, S + 1):
        print("   T%d -> " % s + " ".join(f"{qres['Q'][s-1,j]:.2f}" for j in range(S)))
    print("  1期で上がる確率 p_up: " + ", ".join(f"T{s}:{qres['p_up'][s]:.2f}" for s in range(1, S)))
    print("  定常分布: " + ", ".join(f"T{s}:{qres['stationary'][s-1]:.2f}" for s in range(1, S + 1)))

    if qres["n_artists"] < 20:
        print("[warn] 作家数が少なく Q が不安定。複数作家パネルを増やすこと。")

    vc = validity_check(d, hmap, S)
    if vc:
        print(f"\n[validity] 次期価格 ~ 前期価格(+前期Tier):  R² {vc['r2_price']:.3f} -> {vc['r2_both']:.3f}  "
              f"Tier追加のF検定 p={vc['p']:.4f} (n={vc['n']})")
        print("  " + ("Tierは前期価格を超えて次期価格を予測する(この枠組みが効く)"
                      if vc['p'] < 0.05 else
                      "Tierの追加説明力は弱い(価格が既に状態を代理。予測の旨みは限定的)"))

    mu_s, row0 = target_tier_means(hed, TARGET_WORK, S)
    pi0, pi_desc = current_tier_dist(qres["panel"], TARGET_ARTIST, S, a.start_tier)
    cur_price = float(pi0 @ np.array([np.exp(mu_s[s]) for s in range(1, S + 1)]))
    buy_price = BUY_PRICE_JPY if BUY_PRICE_JPY is not None else cur_price
    print(f"\n[target] artist={TARGET_ARTIST} ({pi_desc})  work: motif={row0['motif']}, "
          f"medium={row0['medium']}, size={TARGET_WORK['size_cm']:.0f}cm")
    print(f"[target] 各Tierでの中央値: " +
          ", ".join(f"T{s}:{np.exp(mu_s[s]):,.0f}" for s in range(1, S + 1)) + " JPY")
    print(f"[target] 現在の期待価格={cur_price:,.0f} JPY  取得価格={buy_price:,.0f} JPY")

    tv, E_s, med_s, net_s = tv_mixture_monthly(qres, mu_s, hed["sigma_s"], hed["Phi_s"], pi0, S)
    k_star = int(tv.loc[tv["net_disc"].idxmax(), "k"])
    sell_now = float((1 - FEE_SELL) * (pi0 @ np.array([hed["Phi_s"][s] * E_s[s-1] for s in range(1, S+1)])))
    print(f"\n[TV mixture monthly] 抜粋(k=1,12,36,60,120)")
    for k in [1, 12, 36, 60, 120]:
        r = tv[tv["k"] == k].iloc[0]
        print(f"  +{k:3d}mo: E[P]={r['E_mix']:,.0f}  帯[{r['p10']:,.0f} .. {r['p90']:,.0f}]  "
              f"純TV(割引)={r['net_disc']:,.0f}")
    print(f"  推奨売却月 k*={k_star} ({k_star//12}年{k_star%12}ヶ月先) "
          f"純TV(割引)={tv.loc[k_star-1,'net_disc']:,.0f} vs 今売る={sell_now:,.0f} JPY")

    st = optimal_stopping_tier(qres, mu_s, hed["sigma_s"], hed["Phi_s"], pi0, S)
    print("[optimal stopping] Tier別の現時点アクション: " +
          ", ".join(f"T{s}:{st['action_now'][s-1]}" for s in range(1, S + 1)))
    cur_tier = int(np.argmax(pi0)) + 1
    print(f"  対象作家の現Tier T{cur_tier} -> {st['action_now'][cur_tier-1]}")

    print(f"\n[Monte Carlo NPV/IRR] (年マーク)")
    rows = []
    for h in range(1, HORIZON_YEARS + 1):
        npvs, cf = simulate_npv(qres, mu_s, hed["sigma_s"], hed["Phi_s"], pi0, S, buy_price, h*12)
        irr = (1 + irr_vec(cf)) ** 12 - 1; iv = irr[np.isfinite(irr)]
        rows.append({"year": h, "E[NPV]": np.mean(npvs), "P(NPV<0)": np.mean(npvs < 0),
                     "E[IRR]": np.mean(iv) if len(iv) else np.nan,
                     "P(IRR<r)": np.mean(iv < R_DISCOUNT) if len(iv) else np.nan})
    mc = pd.DataFrame(rows)
    sh = mc.copy(); sh["E[NPV]"] = sh["E[NPV]"].map(lambda v: f"{v:,.0f}")
    for c in ["P(NPV<0)", "E[IRR]", "P(IRR<r)"]: sh[c] = sh[c].map(lambda v: f"{v:.3f}")
    print(sh.to_string(index=False))

    tv.to_csv("tier_tv_monthly.csv", index=False)
    pd.DataFrame(qres["Q"], index=[f"T{s}" for s in range(1, S+1)],
                 columns=[f"T{s}" for s in range(1, S+1)]).to_csv("transition_matrix.csv")
    make_plots(tv, qres, hed, mu_s, pi0, S, k_star)
    print("\n[done] 図: tier_valuation.png / transition_matrix.png,  "
          "CSV: tier_tv_monthly.csv / transition_matrix.csv")
    print(f"[結論] 現Tier T{cur_tier} -> {st['action_now'][cur_tier-1]} / "
          f"売るなら k*={k_star}ヶ月先付近(割引後純TV最大)。"
          f" p_up(T{cur_tier})={qres['p_up'].get(cur_tier, 0):.2f}")


def make_plots(tv, qres, hed, mu_s, pi0, S, k_star):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    mo = tv["k"].to_numpy()

    ax[0, 0].plot(mo, tv["E_mix"], "-", color="C1", label="E[P] (mixture)")
    ax[0, 0].plot(mo, tv["p50"], "-", color="C0", label="median")
    ax[0, 0].fill_between(mo, tv["p10"], tv["p90"], color="C0", alpha=0.18, label="10–90% band")
    ax[0, 0].set_title("(1) Monthly price / TV (lognormal mixture)")
    ax[0, 0].set_xlabel("months ahead"); ax[0, 0].set_ylabel("JPY")
    ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=0.3)

    for s in range(1, S + 1):
        ax[0, 1].plot(mo, tv[f"pi_T{s}"], "-", label=f"T{s}")
    ax[0, 1].set_title("(2) Tier probability π_{T+k}(s)")
    ax[0, 1].set_xlabel("months ahead"); ax[0, 1].set_ylabel("prob")
    ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=0.3)

    im = ax[1, 0].imshow(qres["Q"], cmap="Blues", vmin=0, vmax=1)
    ax[1, 0].set_xticks(range(S)); ax[1, 0].set_yticks(range(S))
    ax[1, 0].set_xticklabels([f"T{s}" for s in range(1, S+1)])
    ax[1, 0].set_yticklabels([f"T{s}" for s in range(1, S+1)])
    for i in range(S):
        for j in range(S):
            ax[1, 0].text(j, i, f"{qres['Q'][i,j]:.2f}", ha="center", va="center", fontsize=8)
    ax[1, 0].set_title("(3) Transition matrix Q (row=from, col=to)")
    ax[1, 0].set_xlabel("to"); ax[1, 0].set_ylabel("from")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046)

    ax[1, 1].plot(mo, tv["net_disc"], "-", color="C3")
    ax[1, 1].axvline(k_star, color="k", ls="--", lw=0.8, label=f"sell k*={k_star}mo")
    ax[1, 1].set_title("(4) Discounted net TV -> best sell month")
    ax[1, 1].set_xlabel("months ahead"); ax[1, 1].set_ylabel("JPY")
    ax[1, 1].legend(fontsize=8); ax[1, 1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig("tier_valuation.png", dpi=130)

    # 別図: Tier別の対象作品価格分布
    figt, axt = plt.subplots(figsize=(9, 5))
    xs = np.linspace(min(mu_s.values()) - 3, max(mu_s.values()) + 3, 400)
    for s in range(1, S + 1):
        pdf = stats.norm.pdf(xs, mu_s[s], hed["sigma_s"][s])
        axt.plot(np.exp(xs), pdf, label=f"T{s} (median {np.exp(mu_s[s]):,.0f})")
    axt.set_title("Target work price distribution by tier")
    axt.set_xlabel("JPY"); axt.set_xscale("log")
    axt.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axt.legend(fontsize=8); axt.grid(alpha=0.3)
    figt.tight_layout(); figt.savefig("transition_matrix.png", dpi=130)


if __name__ == "__main__":
    main()
