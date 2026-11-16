# -*- coding: utf-8 -*-
"""
hedonic_3: 階層ヘドニック(partial pooling) + 作家別 local linear trend + TV 分布
==============================================================================
(1) ヘドニック(全作家を縦積み, 落札のみ)

    log RP_i = alpha_{a,q} + x_i'(beta + b_a) + eps_i,   eps_i ~ N(0, s2_a)
                                                         b_a   ~ N(0, diag(tau2))

    alpha_{a,q} : 作家 a × 四半期 q の固定効果 = 品質調整済み価格指数(基準プロファイルの価格)
    beta        : 全作家共通のヘドニック係数(マクロ)
    b_a         : 作家 a 固有のずれ。tau2_k が小さい係数ほど共通値へ強く縮む(データが決める)
    推定は罰則付き WLS(= 混合モデルの BLUP)+ tau2, s2_a の EM 更新。

(2) 時系列: 作家ごとに alpha_{a,q}(推定誤差 Var を観測分散に使う)へ Kalman。
    表示用: local linear trend(全期間)  mu_q = mu_{q-1} + delta_{q-1} + eta, delta_q = delta_{q-1} + zeta
    予測用: random walk + 一定ドリフト(直近 DRIFT_WINDOW_Y 年)  mu_q = mu_{q-1} + delta + eta
    予測用ドリフト delta を作家間で経験ベイズ縮小(市場平均へ)。
    季節: alpha_{a,q} = mu_q + s_{quarter(q)} + 誤差, s は全作家共通・合計 0(Q2/Q4 の大型セールと夏枯れ)。
          s を除いた系列に trend を当て(表示用 trend と交互に推定)、予測に s を足し戻す。
    ※ 確率的ドリフトの最終値は SE が大きすぎ、全作家が市場平均に潰れるので予測には使わない。

(3) TV: 入力作品 x* の h 年後の log 価格 ~ N(m, s2)
    m  = mu_{T+h} + x*'(beta+b_a)
    s2 = Var(mu_{T+h}) + Var(x*'(beta+b_a)) + s2_a          (generic: 「こういう作品」の分布)
    購入価格を与えた場合は作品固有の残差 eps0 = log(buy) - 現在の公正価値 が率 rho で持続するとして
    分布を条件付ける(rho=1 で純粋に指数リターン, rho=0 で generic と同じ)。

受賞歴など (作家×時点) の変数は alpha_{a,q} に吸収されてしまうので、将来は
(2) の段階で「指数 ~ 受賞」(イベントスタディ)として入れる。Motif は x に列を足せば入る。
"""
import os, glob, warnings
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy import stats, optimize

import calibrate                                   # 同じフォルダ: 売却コスト・持続率 rho の推定
import paths                                       # code/paths.py: フォルダ構成

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- config ----------------
DATA_DIR = paths.CLEAN                             # data/clean/(ingest_sheets.py の出力)
FX_PATH  = os.path.join(paths.REF, "fx_rates.csv")
BIRTH_PATH = os.path.join(paths.REF, "artist_birth_years.csv")   # 制作年の誤り(生年より前など)を除くのに使う
MIN_AGE_AT_CREATION = 10                           # 生年 + この年数より前の制作年は入力ミスとして欠損扱い
FX_CONST = {"USD": 1.0, "CAD": 0.73, "MXN": 0.055, "SEK": 0.095, "PHP": 0.018, "NZD": 0.60,
            "MYR": 0.22, "ZAR": 0.055, "PLN": 0.25, "INR": 0.012, "DKK": 0.145}  # 表に無い通貨

MIN_LOTS   = 30          # 落札がこれ未満の作家はモデルから外す
SIZE_MAX   = 1000.0      # cm。0 以下・これ超は欠損扱い
ED_MAX     = 5000        # エディション数がこれ超は入力ミスとして欠損扱い
MED_MIN, HOUSE_MIN, PLACE_MIN = 200, 300, 300   # pool 全体でこれ未満のカテゴリは Other へ
BASE = {"medium": "Print", "house": "Christie's", "place": "USA"}
SLOPE_MEDIA = ["Painting", "Work on Paper", "Sculpture", "Other", "Cardboard"]  # medium 別サイズ弾力性
MIN_COL_N  = 20          # 作家内でこの件数以上ある列だけ tau2 推定に使う
TAU2_DEFAULT = 0.10      # 推定に使える作家が 3 未満の列の tau2(sd≈0.32)
EM_ITER    = 40

MIN_Q_MLE  = 20          # 観測四半期がこれ未満の作家は trend 分散を pool 中央値で固定
DRIFT_WINDOW_Y = 15      # 予測用ドリフトを推定する直近年数(10年だと 2021 年以降の調整で市場 -2%/年, 全期間だと +6%/年)
SEASONAL   = True        # 四半期の季節効果(全作家共通, 合計 0)を指数から除いて trend を当て、予測に足し戻す
SEAS_ITER  = 2           # 季節効果 <-> 表示用 trend の交互推定の回数

SELLER_COMMISSION = 0.05 # 売り手手数料(ハンマー価格に対する率)。データに無いので設定値。交渉次第で 0〜10%+
R_DISCOUNT = 0.08        # 要求収益率(年)。投資方針として決める値
# 以下 2 つは calibrate.py の推定値(model["calib"])が無い旧モデル用のフォールバック
SELL_COST  = 0.25        # RP(買い手手数料込み)に対する売却コスト率: 買い手手数料+売り手手数料
EPS_PERSIST = 0.7        # 購入価格を与えた時、作品固有プレミアムの持続率 rho


# ============================================================
# 1. データ
# ============================================================
def _fx_lookup(path=FX_PATH):
    if not os.path.exists(path):
        return {}
    t = pd.read_csv(path)
    return {c: g.set_index("year")["rate"].sort_index() for c, g in t.groupby("currency")}


def _rate(year, ccy, fx):
    if ccy in fx:
        s = fx[ccy]
        y = min(max(year, s.index.min()), s.index.max())      # 範囲外は端の年
        return float(s.loc[y])
    return FX_CONST.get(ccy, np.nan)


def _norm_house(s):
    return (s.fillna("Unknown").str.replace("’", "'", regex=False)
             .str.replace("´", "'", regex=False).str.strip())


def _collapse(s, k, keep=()):
    vc = s.value_counts()
    ok = set(vc[vc >= k].index) | set(keep)
    return s.where(s.isin(ok), "Other")


def load_panel(data_dir=DATA_DIR, verbose=True, until=None):
    """until: この日付以前の落札だけ使う(バックテスト用)。省略時は今日まで。"""
    fx = _fx_lookup()
    frames = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        if os.path.basename(f).startswith("_"):
            continue
        d = pd.read_csv(f)
        d["artist"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["Auction_date"], errors="coerce")
    last = pd.Timestamp.today() if until is None else pd.Timestamp(until)
    df = df[df["date"].notna() & (df["RP"] > 0) & (df["date"] <= last)].copy()

    yr = df["date"].dt.year
    rate = np.array([_rate(y, c, fx) for y, c in zip(yr, df["Currency"])])
    bad = ~np.isfinite(rate)
    if bad.any() and verbose:
        print(f"[fx] 換算不能 {bad.sum()} 行を除外: {sorted(df.loc[bad, 'Currency'].unique())}")
    df["rp_usd"] = df["RP"] * rate
    df = df[~bad].copy()

    n = df.groupby("artist").size()
    small = n[n < MIN_LOTS]
    if len(small) and verbose:
        print(f"[data] 落札 {MIN_LOTS} 件未満で除外: " +
              ", ".join(f"{a}({k})" for a, k in small.items()))
    df = df[df["artist"].isin(n[n >= MIN_LOTS].index)].copy()

    size = df["Size"].where((df["Size"] > 0) & (df["Size"] <= SIZE_MAX))
    df["size_missing"] = size.isna().astype(float)
    df["size_cm"] = size.fillna(df.assign(s=size).groupby("artist")["s"].transform("median"))
    df["size_cm"] = df["size_cm"].fillna(size.median())

    if os.path.exists(BIRTH_PATH) and "Creation_year" in df:
        birth = pd.read_csv(BIRTH_PATH).set_index("artist")["birth_year"]
        lim = df["artist"].map(birth) + MIN_AGE_AT_CREATION
        bad = df["Creation_year"] < lim
        if bad.any():
            if verbose:
                print(f"[data] 制作年が生年 + {MIN_AGE_AT_CREATION} 年より前の {int(bad.sum())} 行は制作年を欠損扱い: "
                      + ", ".join(f"{a}({n})" for a, n in df.loc[bad, "artist"].value_counts().items()))
            df.loc[bad, "Creation_year"] = np.nan
    add_vintage_edition(df)

    med = df["Medium"].fillna("Unknown").replace({"Unknown": "Other"})
    df["medium"] = _collapse(med, MED_MIN, keep=[BASE["medium"]])
    df["house"] = _collapse(_norm_house(df["Auction_house"]), HOUSE_MIN, keep=[BASE["house"]])
    df["place"] = _collapse(df["Auction_place"].fillna("Unknown"), PLACE_MIN, keep=[BASE["place"]])
    df["y"] = np.log(df["rp_usd"])
    df["q"] = df["date"].dt.to_period("Q")
    return df.sort_values(["artist", "date"]).reset_index(drop=True)


def add_vintage_edition(d):
    """制作年 -> 売却時の作品年齢 log(1+age)、エディション数 -> log(ed)。欠損は 0 + 欠損フラグ。
    作家×四半期の固定効果の下では「制作年」と「売却時の年齢」は同じ情報(=ヴィンテージ効果)。"""
    cy = d["Creation_year"] if "Creation_year" in d else pd.Series(np.nan, index=d.index)
    age = (d["date"].dt.year - cy).where(lambda a: a >= 0)
    d["age_missing"] = age.isna().astype(float)
    d["log_age"] = np.log1p(age).fillna(0.0)
    ed = d["Edition"] if "Edition" in d else pd.Series(np.nan, index=d.index)
    ed = pd.to_numeric(ed, errors="coerce").where(lambda e: (e >= 1) & (e <= ED_MAX))
    d["edition_missing"] = ed.isna().astype(float)
    d["log_edition"] = np.log(ed).fillna(0.0)
    return d


# ============================================================
# 2. 設計
# ============================================================
class Design:
    """カテゴリ水準と size 基準を保持し、学習データにも予測入力にも同じ列を作る。"""

    def __init__(self, df):
        self.ref_size = float(df["size_cm"].median())
        self.levels = {c: sorted(df[c].unique()) for c in ["medium", "house", "place"]}
        self.slope_media = [m for m in SLOPE_MEDIA if m in self.levels["medium"]]
        cols = [f"medium={m}" for m in self.levels["medium"] if m != BASE["medium"]]
        cols += ["log_size", "log_size^2"] + [f"log_size x {m}" for m in self.slope_media]
        cols += [f"house={h}" for h in self.levels["house"] if h != BASE["house"]]
        cols += [f"place={p}" for p in self.levels["place"] if p != BASE["place"]]
        cols += ["size_missing"]
        # 制作年・エディション(データに変動がある時だけ。旧 CSV では入らない)
        for c in ["log_age", "log_age^2", "age_missing", "log_edition", "edition_missing"]:
            base = df[c.replace("^2", "")] ** (2 if c.endswith("^2") else 1)
            if base.std() > 0:
                cols.append(c)
        self.cols = cols
        self.cols, self.dropped = self._drop_collinear(df)

    def _drop_collinear(self, df, tol=1e-8):
        """作家×四半期の固定効果を除いた後に他の列の線形結合になる列を落とす
        (例: 韓国の落札が全て Korea Premier / Seoul Auction だと place=South Korea = 2 ハウスの和)。"""
        X = self.matrix(df)
        g = pd.factorize(pd.MultiIndex.from_arrays([df["artist"], df["q"]]))[0]
        Xw = X - pd.DataFrame(X).groupby(g).transform("mean").to_numpy()
        keep, basis = [], np.zeros((Xw.shape[0], 0))
        for j in range(Xw.shape[1]):
            v = Xw[:, j]
            if basis.shape[1]:
                v = v - basis @ (basis.T @ v)
            nv = np.linalg.norm(v)
            if nv > tol * max(np.linalg.norm(Xw[:, j]), 1.0) and nv > 1e-6:
                keep.append(j); basis = np.column_stack([basis, v / nv])
        dropped = [c for j, c in enumerate(self.cols) if j not in keep]
        if dropped:
            print(f"[design] 他の列と完全に共線なので除外: {dropped}")
        return [self.cols[j] for j in keep], dropped

    def matrix(self, d):
        ls = np.log(d["size_cm"].to_numpy(float)) - np.log(self.ref_size)
        out = {}
        for c in self.cols:
            if c.startswith("medium="):
                out[c] = (d["medium"] == c[7:]).to_numpy(float)
            elif c == "log_size":
                out[c] = ls
            elif c == "log_size^2":
                out[c] = ls ** 2
            elif c.startswith("log_size x "):
                out[c] = ls * (d["medium"] == c[11:]).to_numpy(float)
            elif c.startswith("house="):
                out[c] = (d["house"] == c[6:]).to_numpy(float)
            elif c.startswith("place="):
                out[c] = (d["place"] == c[6:]).to_numpy(float)
            elif c.endswith("^2"):
                out[c] = d[c[:-2]].to_numpy(float) ** 2
            else:                                          # size_missing, log_age, log_edition, ...
                out[c] = d[c].to_numpy(float)
        return np.column_stack([out[c] for c in self.cols])

    def target_row(self, medium, size_cm, house, place, creation_year=None, edition=None, sale_year=None):
        house = _norm_house(pd.Series([house]))[0]
        row = pd.DataFrame({
            "medium": [medium if medium in self.levels["medium"] else "Other"],
            "house":  [house if house in self.levels["house"] else "Other"],
            "place":  [place if place in self.levels["place"] else "Other"],
            "size_cm": [float(size_cm)], "size_missing": [0.0],
            "date": [pd.Timestamp(year=int(sale_year), month=7, day=1)],
            "Creation_year": [np.nan if creation_year is None else float(creation_year)],
            "Edition": [np.nan if edition is None else float(edition)]})
        add_vintage_edition(row)
        used = row.drop(columns=["date"]).iloc[0].to_dict()
        return self.matrix(row)[0], used


# ============================================================
# 3. 階層ヘドニック(罰則付き WLS + EM)
# ============================================================
def fit_hedonic(df, verbose=True):
    des = Design(df)
    X = des.matrix(df)
    n, K = X.shape
    artists = sorted(df["artist"].unique()); A = len(artists)
    a_idx = df["artist"].map({a: i for i, a in enumerate(artists)}).to_numpy()
    aq = pd.MultiIndex.from_arrays([df["artist"], df["q"]])
    aq_codes, aq_uniq = pd.factorize(aq)
    Q = len(aq_uniq)
    y = df["y"].to_numpy()

    # 疎な設計 Z = [alpha(Q) | beta(K) | b_1..b_A (A*K)]
    rows = np.arange(n)
    D = sp.csr_matrix((np.ones(n), (rows, aq_codes)), shape=(n, Q))
    Xs = sp.csr_matrix(X)
    Xr, Xc = Xs.nonzero()
    B = sp.csr_matrix((Xs.data, (Xr, a_idx[Xr] * K + Xc)), shape=(n, A * K))
    Z = sp.hstack([D, Xs, B]).tocsr()
    P = Z.shape[1]
    off_b = Q + K

    # 列ごとに「作家内で十分な件数がある」作家
    nz = np.zeros((A, K))
    for i in range(A):
        nz[i] = (X[a_idx == i] != 0).sum(axis=0)
    informative = nz >= MIN_COL_N

    s2 = np.full(A, np.var(y) * 0.5)
    tau2 = np.full(K, 0.1)
    for it in range(EM_ITER):
        w = 1.0 / s2[a_idx]
        ZtW = Z.T.multiply(w).tocsr()
        M = (ZtW @ Z).toarray()
        pen = np.zeros(P); pen[off_b:] = np.tile(1.0 / tau2, A)
        M[np.diag_indices(P)] += pen
        rhs = ZtW @ y
        cf = np.linalg.cholesky(M)
        theta = np.linalg.solve(cf.T, np.linalg.solve(cf, rhs))
        resid = y - Z @ theta
        # s2_a: 作家内残差分散
        s2_new = np.array([np.mean(resid[a_idx == i] ** 2) for i in range(A)])
        # tau2_k: informative な作家の (b^2 + Var b) の平均
        Linv = np.linalg.inv(cf)
        var_all = np.einsum("ij,ij->j", Linv, Linv)          # diag(M^-1)
        b = theta[off_b:].reshape(A, K); vb = var_all[off_b:].reshape(A, K)
        tau2_new = tau2.copy()
        for k in range(K):
            m = informative[:, k]
            tau2_new[k] = (np.mean(b[m, k] ** 2 + vb[m, k]) if m.sum() >= 3 else TAU2_DEFAULT)
        tau2_new = np.maximum(tau2_new, 1e-4)
        delta = np.max(np.abs(np.log(tau2_new) - np.log(tau2)))
        tau2, s2 = tau2_new, s2_new
        if delta < 1e-3:
            break
    if verbose:
        print(f"[hedonic] n={n} artists={A} artist-quarters={Q} K={K}  EM iter={it+1}")

    Minv = Linv.T @ Linv
    alpha = pd.Series(theta[:Q], index=aq_uniq)
    alpha_var = pd.Series(var_all[:Q], index=aq_uniq)
    beta = theta[Q:Q + K]
    cov_beta = Minv[Q:Q + K, Q:Q + K]
    b = theta[off_b:].reshape(A, K)
    # 作家別の (beta+b_a) とその共分散
    beta_a, cov_a = {}, {}
    for i, a in enumerate(artists):
        sl = slice(off_b + i * K, off_b + (i + 1) * K)
        beta_a[a] = beta + b[i]
        cov_a[a] = (cov_beta + Minv[sl, sl] + Minv[Q:Q + K, sl] + Minv[sl, Q:Q + K])
    yhat = Z @ theta
    return {"design": des, "artists": artists, "cols": des.cols,
            "beta": beta, "beta_se": np.sqrt(np.diag(cov_beta)), "tau": np.sqrt(tau2),
            "beta_a": beta_a, "cov_a": cov_a, "n_col": pd.DataFrame(nz, index=artists, columns=des.cols),
            "informative": pd.DataFrame(informative, index=artists, columns=des.cols),
            "sigma_a": pd.Series(np.sqrt(s2), index=artists),
            "alpha": alpha, "alpha_var": alpha_var,
            "R2": 1 - np.var(y - yhat) / np.var(y),
            "n_by_artist": df.groupby("artist").size()}


# ============================================================
# 4. local linear trend(観測分散が時点ごとに異なる Kalman)
# ============================================================
_T = np.array([[1.0, 1.0], [0.0, 1.0]])


def kalman_llt(y, r, s2_eta, s2_zeta, s2_irr):
    n = len(y)
    a = np.array([np.nan_to_num(y[np.isfinite(y)][0]), 0.0])
    Pm = np.diag([10.0, 0.1 ** 2 * 10])                  # 拡散的な初期値
    Qm = np.diag([s2_eta, s2_zeta])
    af, Pf, ap, Pp = np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 2)), np.zeros((n, 2, 2))
    ll, nobs = 0.0, 0
    for t in range(n):
        if t > 0:
            a = _T @ a; Pm = _T @ Pm @ _T.T + Qm
        ap[t], Pp[t] = a, Pm
        if np.isfinite(y[t]):
            F = Pm[0, 0] + r[t] + s2_irr
            v = y[t] - a[0]
            Kg = Pm[:, 0] / F
            if nobs >= 2:                                 # 拡散初期分は尤度から外す
                ll += -0.5 * (np.log(2 * np.pi * F) + v * v / F)
            a = a + Kg * v
            Pm = Pm - np.outer(Kg, Pm[0, :])
            nobs += 1
        af[t], Pf[t] = a, Pm
    # RTS smoother
    as_, Ps = af.copy(), Pf.copy()
    for t in range(n - 2, -1, -1):
        J = Pf[t] @ _T.T @ np.linalg.inv(Pp[t + 1])
        as_[t] = af[t] + J @ (as_[t + 1] - ap[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
    return ll, af, Pf, as_, Ps


def fit_trend(y, r, slope=True, fixed=None):
    """slope=True: local linear trend(表示用) / False: random walk + 一定ドリフト(予測用)。
    params は常に [s2_eta, s2_zeta, s2_irr]。"""
    if fixed is not None:
        th = np.asarray(fixed, float)
    else:
        def unpack(p):
            e = np.exp(p)
            return e if slope else np.array([e[0], 0.0, e[1]])
        inits = ([-5, -12, -4], [-3, -9, -2], [-7, -14, -6]) if slope else ([-5, -4], [-3, -2], [-7, -6])
        best = None
        for init in inits:
            o = optimize.minimize(lambda p: -kalman_llt(y, r, *unpack(p))[0], init,
                                  method="Nelder-Mead",
                                  options={"maxiter": 2000, "xatol": 1e-3, "fatol": 1e-4})
            if best is None or o.fun < best.fun:
                best = o
        th = unpack(best.x)
    ll, af, Pf, as_, Ps = kalman_llt(y, r, *th)
    return {"params": th, "ll": ll, "af": af, "Pf": Pf, "as": as_, "Ps": Ps, "fixed": fixed is not None}


def _fit_group(series, slope):
    """観測が十分な作家は MLE、薄い作家は MLE 作家の中央値パラメータで固定。"""
    rich = [a for a, (y, _, _) in series.items() if np.isfinite(y).sum() >= MIN_Q_MLE]
    out = {a: fit_trend(*series[a][:2], slope=slope) for a in rich}
    pooled = np.median(np.array([out[a]["params"] for a in rich]), axis=0)
    for a in series:
        if a not in out:
            out[a] = fit_trend(*series[a][:2], slope=slope, fixed=pooled)
        out[a]["grid"] = series[a][2]
    return out, pooled


def _series(hed, end_q, seas):
    """作家ごとの (季節調整済み alpha, 観測分散, 四半期グリッド) と生の alpha。"""
    full, raw = {}, {}
    for a in hed["artists"]:
        al = hed["alpha"].xs(a, level=0); av = hed["alpha_var"].xs(a, level=0)
        grid = pd.period_range(al.index.min(), end_q, freq="Q")
        y, r = al.reindex(grid).to_numpy(), av.reindex(grid).fillna(1.0).to_numpy()
        raw[a] = y
        full[a] = (y - seas[np.asarray(grid.quarter) - 1], r, grid)
    return full, raw


def estimate_seasonal(full, raw, disp):
    """表示用 trend の平滑値からの alpha の乖離を四半期(Q1..Q4)ごとに精度加重平均し、合計 0 に中心化。
    重み = 1/(alpha の推定分散 + 不規則成分の分散)。返り値は (効果, SE) の長さ 4 配列。"""
    num, den = np.zeros(4), np.zeros(4)
    for a, (_, r, grid) in full.items():
        d = raw[a] - disp[a]["as"][:, 0]
        w = 1 / (r + disp[a]["params"][2])
        ok = np.isfinite(d); qi = np.asarray(grid.quarter)[ok] - 1
        np.add.at(num, qi, w[ok] * d[ok])
        np.add.at(den, qi, w[ok])
    m = num / den
    return m - m.mean(), np.sqrt(1 / den)


def fit_indices(hed, end_q, verbose=True):
    """作家ごとに alpha_{a,q} を四半期グリッドに並べ、
    seas: 全作家共通の四半期季節効果(SEASONAL=False なら 0)
    disp: 全期間の local linear trend(季節調整済み指数の表示用)
    fc  : 直近 DRIFT_WINDOW_Y 年の random walk + drift(予測・ドリフト推定用, 季節調整済み)"""
    seas, seas_se = np.zeros(4), np.zeros(4)
    full, raw = _series(hed, end_q, seas)
    disp, _ = _fit_group(full, slope=True)
    for _ in range(SEAS_ITER if SEASONAL else 0):
        seas, seas_se = estimate_seasonal(full, raw, disp)
        full, raw = _series(hed, end_q, seas)
        disp, _ = _fit_group(full, slope=True)
    start_win = end_q - 4 * DRIFT_WINDOW_Y
    win = {}
    for a, (y, r, grid) in full.items():
        keep = grid >= start_win
        win[a] = (y[keep], r[keep], grid[keep])
    fc, pooled = _fit_group(win, slope=False)
    out = {a: {"disp": disp[a], "fc": fc[a], "alpha": raw[a], "alpha_var": full[a][1],
               "grid": full[a][2], "n_q_obs": int(np.isfinite(raw[a]).sum()),
               "n_q_obs_window": int(np.isfinite(win[a][0]).sum())} for a in full}
    out = {"artists": out, "seasonal": seas, "seasonal_se": seas_se}
    if verbose:
        if SEASONAL:
            print("[season] 四半期効果 " + ", ".join(f"Q{i+1} {e:+.3f}(±{s:.3f})"
                                                for i, (e, s) in enumerate(zip(seas, seas_se))))
        nfix = sum(fc[a]["fixed"] for a in fc)
        print(f"[trend] 予測用 RW+drift(直近 {DRIFT_WINDOW_Y} 年): MLE {len(fc)-nfix} 作家 / "
              f"pooled 固定 {nfix} 作家 (pooled sd: level {np.sqrt(pooled[0]):.3f}, "
              f"irr {np.sqrt(pooled[2]):.3f} /四半期)")
    return out, pooled


def shrink_drift(trends):
    """予測用モデルの最終時点ドリフトを DerSimonian-Laird で作家間縮小(経験ベイズ)。"""
    arts = list(trends)
    d = np.array([trends[a]["fc"]["af"][-1, 1] for a in arts])
    v = np.array([trends[a]["fc"]["Pf"][-1, 1, 1] for a in arts])
    w = 1 / v
    dbar = np.sum(w * d) / np.sum(w)
    Qs = np.sum(w * (d - dbar) ** 2)
    tau2 = max(0.0, (Qs - (len(d) - 1)) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
    # 市場平均は作家間のばらつき tau2 も入れた重みで取り直す(下の縮小と同じ前提にする)。
    # 1/v だけだと推定誤差の小さい大手数人(Hockney・Warhol)がほぼ平均を決めてしまう
    wr = 1 / (v + tau2)
    dbar = np.sum(wr * d) / np.sum(wr)
    if tau2 > 0:
        prec = 1 / v + 1 / tau2
        ds = (d / v + dbar / tau2) / prec
        vs = 1 / prec
    else:
        ds = np.full_like(d, dbar); vs = np.full_like(d, 1 / np.sum(w))
    tab = pd.DataFrame({"drift_raw_q": d, "drift_raw_se_q": np.sqrt(v),
                        "drift_shrunk_q": ds, "drift_shrunk_se_q": np.sqrt(vs)}, index=arts)
    tab["growth_raw_y"] = np.exp(4 * tab["drift_raw_q"]) - 1
    tab["growth_shrunk_y"] = np.exp(4 * tab["drift_shrunk_q"]) - 1
    return tab, {"drift_market_q": dbar, "tau_drift_q": np.sqrt(tau2)}


# ============================================================
# 5. まとめて推定
# ============================================================
def fit_all(data_dir=DATA_DIR, verbose=True, until=None):
    df = load_panel(data_dir, verbose, until)
    end_q = df["q"].max()
    if verbose:
        print(f"[data] {df['artist'].nunique()} 作家, 落札 {len(df)} 件, "
              f"{df['date'].min().date()} – {df['date'].max().date()} (予測起点 {end_q})")
    hed = fit_hedonic(df, verbose)
    ind, pooled = fit_indices(hed, end_q, verbose)
    trends = ind["artists"]
    drift, market = shrink_drift(trends)
    if verbose:
        print(f"[drift] 市場平均ドリフト {np.exp(4*market['drift_market_q'])-1:+.1%}/年, "
              f"作家間 sd {4*market['tau_drift_q']:.3f}(log/年)")
    calib = calibrate.calibrate(df, hed, verbose)
    return {"hed": hed, "trends": trends, "pooled_trend": pooled, "drift": drift,
            "market": market, "end_q": end_q,
            "seasonal": ind["seasonal"], "seasonal_se": ind["seasonal_se"], "calib": calib,
            "config": {"DRIFT_WINDOW_Y": DRIFT_WINDOW_Y, "SELL_COST": SELL_COST, "R_DISCOUNT": R_DISCOUNT,
                       "EPS_PERSIST": EPS_PERSIST, "SEASONAL": SEASONAL,
                       "SELLER_COMMISSION": SELLER_COMMISSION}}


# ============================================================
# 6. 予測: 指数の h 四半期先
# ============================================================
def forecast_index(model, artist, h_q):
    tr = model["trends"][artist]["fc"]; dr = model["drift"].loc[artist]
    a = tr["af"][-1].copy(); P = tr["Pf"][-1].copy()
    # ドリフトを縮小値に置き換え(共分散は相関を保ってスケール)
    scale = dr["drift_shrunk_se_q"] / dr["drift_raw_se_q"]
    a[1] = dr["drift_shrunk_q"]
    P[0, 1] *= scale; P[1, 0] *= scale; P[1, 1] = dr["drift_shrunk_se_q"] ** 2
    s2_eta, s2_zeta, _ = tr["params"]
    Qm = np.diag([s2_eta, s2_zeta])
    mean, var = [a[0]], [P[0, 0]]
    for _ in range(h_q):
        a = _T @ a; P = _T @ P @ _T.T + Qm
        mean.append(a[0]); var.append(P[0, 0])
    # 季節効果を足し戻す(旧 model.pkl には無いので 0 扱い)
    qi = np.asarray(pd.period_range(model["end_q"], periods=h_q + 1, freq="Q").quarter) - 1
    s = np.asarray(model.get("seasonal", np.zeros(4)))[qi]
    s_var = np.asarray(model.get("seasonal_se", np.zeros(4)))[qi] ** 2
    return np.array(mean) + s, np.array(var) + s_var        # index 0 = 現在(end_q)


def value_work(model, artist, medium, size_cm, house="Christie's", place="USA",
               horizon_y=5, buy_price=None, sell_cost=None, r=None, rho=None,
               creation_year=None, edition=None, seller_commission=None, buy_cost=0.0):
    """入力作品の TV 分布(年ごと)。buy_price を与えると作品固有プレミアムを持続率 rho で条件付け。
    sell_cost / rho を省くと model["calib"] の推定値(売却コストはハウス×価格帯の買い手手数料 +
    売り手手数料 SELLER_COMMISSION)を使う。
    buy_cost: 購入価格に上乗せされる費用率(仲介手数料など)。条件付けは buy_price、損益は
    取得コスト buy_price x (1 + buy_cost) に対して計算する。"""
    if artist not in model["hed"]["artists"]:
        raise ValueError(f"モデルに無い作家: {artist}. 候補: {model['hed']['artists']}")
    cfg = model["config"]
    calib = model.get("calib")                     # 旧 model.pkl には無い -> 設定値
    r = cfg["R_DISCOUNT"] if r is None else r
    if rho is None:
        rho = calib["rho"] if calib and calib.get("rho") is not None else cfg["EPS_PERSIST"]
    hed = model["hed"]
    # 制作年はヴィンテージ効果として評価起点(現在)の年齢で固定する
    x, used = hed["design"].target_row(medium, size_cm, house, place, creation_year, edition,
                                       sale_year=model["end_q"].year)
    q = float(x @ hed["beta_a"][artist]); var_q = float(x @ hed["cov_a"][artist] @ x)
    s2_eps = float(hed["sigma_a"][artist] ** 2)
    mu, vmu = forecast_index(model, artist, 4 * horizon_y)

    fair_now_med = np.exp(mu[0] + q)
    rp_hp = None
    if sell_cost is None and calib:
        # 価格帯は現在の公正価値(中央値)のハンマー価格で決める(大手の RP/HP ≈ 1.25 で換算)
        sc = cfg.get("SELLER_COMMISSION", SELLER_COMMISSION) if seller_commission is None else seller_commission
        sell_cost, rp_hp = calibrate.sell_cost(calib, used["house"], fair_now_med / 1.25, sc)
    elif sell_cost is None:
        sell_cost = cfg["SELL_COST"]
    eps0 = 0.0 if buy_price is None else np.log(buy_price) - (mu[0] + q)
    rows = []
    for yrs in range(0, horizon_y + 1):
        k = 4 * yrs
        if buy_price is None:
            m = mu[k] + q
            s2 = vmu[k] + var_q + s2_eps
        else:  # 指数の増分リスク + 残差の非持続分 + 水準推定誤差の非持続分
            m = mu[k] + q + rho * eps0
            s2 = (vmu[k] - vmu[0]) + (1 - rho ** 2) * s2_eps + (1 - rho) ** 2 * (vmu[0] + var_q)
            s2 = max(s2, 1e-8)
        s = np.sqrt(s2)
        disc = (1 + r) ** yrs
        row = {"year": yrs, "mean": np.exp(m + s2 / 2), "median": np.exp(m), "sd_log": s}
        for p in (5, 25, 75, 95):
            row[f"p{p}"] = np.exp(m + stats.norm.ppf(p / 100) * s)
        row["net_mean_disc"] = (1 - sell_cost) * row["mean"] / disc
        if buy_price is not None and yrs > 0:
            basis = buy_price * (1 + buy_cost)          # 取得コスト(購入手数料込み)
            thr = np.log(basis * disc / (1 - sell_cost))
            row["P_beat_cost"] = 1 - stats.norm.cdf((thr - m) / s)
            row["NPV_ratio"] = row["net_mean_disc"] / basis - 1
            for p in (5, 25, 50, 75, 95):               # IRR の分位点(TV の分位点から単調に決まる)
                tv = np.exp(m + stats.norm.ppf(p / 100) * s)
                row["IRR_median" if p == 50 else f"IRR_p{p}"] = ((1 - sell_cost) * tv / basis) ** (1 / yrs) - 1
        rows.append(row)
    tab = pd.DataFrame(rows)
    return {"table": tab, "used": used, "x_beta": q, "fair_now_median": fair_now_med,
            "fair_now_mean": np.exp(mu[0] + q + 0.5 * (vmu[0] + var_q + s2_eps)),
            "eps0": eps0, "drift": model["drift"].loc[artist].to_dict(),
            "sigma_eps": np.sqrt(s2_eps), "buy_price": buy_price,
            "params": {"sell_cost": sell_cost, "buy_cost": buy_cost, "r": r, "rho": rho, "rp_hp": rp_hp,
                       "estimated": bool(calib)}}
