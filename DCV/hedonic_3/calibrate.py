# -*- coding: utf-8 -*-
"""
TV 計算の前提値をデータから推定する(fit.py から呼ばれ、結果は model["calib"] に入る)
=====================================================================================
(1) 買い手手数料: RP / HP(手数料込み価格 / ハンマー価格)をハウス × 価格帯ごとに中央値で。
    RP = HP の行(手数料が記録されていない)は除く。直近 PREMIUM_SINCE 年以降を使う。
    売却コスト = 1 - (1 - SELLER_COMMISSION) / (RP/HP)
    売り手手数料はデータに無いので h3.SELLER_COMMISSION(設定値)を使う。
(2) 持続率 rho: 同じ作品が 2 回以上売られたリピートセールで、2 回目のヘドニック残差を
    1 回目の残差に回帰した傾き(= value_work の rho の定義)。作品クラスタ SE。
    同一作品の判定: 作家・タイトル・縦・横・制作年・種別の一致。Print・エディション付き・
    同じ作家で 3 通り以上のサイズに現れるタイトル(Untitled など)は除き、同日の重複行は 1 つにする。
"""
import numpy as np, pandas as pd

PREMIUM_SINCE = 2020
BANDS = [0, 1e4, 1e5, 1e6, np.inf]                  # ハンマー価格 USD
BAND_LABELS = ["<10k", "10k-100k", "100k-1M", "1M+"]
MIN_N_CELL = 30                                     # ハウス×価格帯の件数がこれ未満なら価格帯全体の値
GENERIC_SIZES = 3
MIN_GAP_Y = 0.1


def band_of(hp_usd):
    return pd.cut(pd.Series(hp_usd, dtype=float), BANDS, labels=BAND_LABELS, right=False).astype(str)


def buyer_premium(df):
    """ハウス × 価格帯の RP/HP 中央値。件数が少ないセルは価格帯全体(全ハウス)の中央値で埋める。"""
    d = df.assign(ratio=df["RP"] / df["HP"])
    since = min(PREMIUM_SINCE, int(df["date"].dt.year.max()) - 5)   # 過去時点まででの推定(バックテスト)にも対応
    d = d[(d["ratio"] > 1.0005) & (d["ratio"] < 1.45) & (d["date"].dt.year >= since)].copy()
    d["band"] = band_of(d["rp_usd"] / d["ratio"]).to_numpy()
    cell = d.groupby(["house", "band"])["ratio"].agg(["median", "size"])
    by_band = d.groupby("band")["ratio"].median().reindex(BAND_LABELS).fillna(d["ratio"].median())
    houses = sorted(df["house"].unique())
    rows = []
    for h in houses:
        for b in BAND_LABELS:
            n = int(cell["size"].get((h, b), 0))
            pooled = n < MIN_N_CELL
            rows.append({"house": h, "band": b, "rp_hp": float(by_band[b] if pooled else cell["median"][(h, b)]),
                         "n": n, "pooled": pooled})
    return pd.DataFrame(rows)


def residuals(df, hed):
    """各落札のヘドニック残差 log RP - alpha_{a,q} - x'(beta + b_a)。"""
    X = hed["design"].matrix(df)
    al = hed["alpha"].reindex(pd.MultiIndex.from_arrays([df["artist"], df["q"]])).to_numpy()
    B = np.vstack([hed["beta_a"][a] for a in df["artist"]])
    return df["y"].to_numpy() - al - np.sum(X * B, axis=1)


def repeat_pairs(df, e):
    s = df.assign(e=e)
    s = s[(s["Medium"] != "Print") & s["Title"].notna() & s["Height"].notna() & s["Width"].notna()].copy()
    ed = pd.to_numeric(s["Edition"], errors="coerce")
    s = s[ed.isna() | (ed <= 1)]
    s["t"] = s["Title"].str.lower().str.strip()
    n_size = s.groupby(["artist", "t"])[["Height", "Width"]].apply(lambda x: len(x.drop_duplicates()))
    generic = set(n_size[n_size >= GENERIC_SIZES].index)
    s = s[[(a, t) not in generic for a, t in zip(s["artist"], s["t"])]]
    key = ["artist", "t", "Height", "Width", "Creation_year", "Medium"]
    s = s.drop_duplicates(key + ["date"]).sort_values(key + ["date"])
    s["wid"] = s.groupby(key, dropna=False).ngroup()
    g = s.groupby("wid")
    p = s.assign(e1=g["e"].shift(), d1=g["date"].shift()).dropna(subset=["e1"])
    p["gap_y"] = (p["date"] - p["d1"]).dt.days / 365.25
    return p[p["gap_y"] > MIN_GAP_Y][["artist", "Title", "Medium", "wid", "d1", "date", "gap_y", "e1", "e"]]


def slope(p):
    """e2 = c + rho e1 の OLS と作品クラスタ SE。"""
    x, y = p["e1"].to_numpy(), p["e"].to_numpy()
    xc = x - x.mean()
    b = float(xc @ (y - y.mean()) / (xc @ xc))
    r = y - y.mean() - b * xc
    sc = pd.Series(xc * r).groupby(p["wid"].to_numpy()).sum()
    return b, float(np.sqrt((sc ** 2).sum()) / (xc @ xc)), len(p), int(p["wid"].nunique())


def estimate_rho(p):
    big = ["Andy Warhol", "Yayoi Kusama", "Takashi Murakami"]
    specs = {"全ペア": p,
             "間隔 2 年未満": p[p["gap_y"] < 2], "間隔 2〜5 年": p[(p["gap_y"] >= 2) & (p["gap_y"] < 5)],
             "間隔 5 年以上": p[p["gap_y"] >= 5],
             "Warhol・草間・村上": p[p["artist"].isin(big)], "それ以外の作家": p[~p["artist"].isin(big)],
             "Painting のみ": p[p["Medium"] == "Painting"], "1 回目の残差 |e|<1.5": p[p["e1"].abs() < 1.5]}
    rows = [dict(zip(["spec", "rho", "se", "n_pairs", "n_works"], (k, *slope(v)))) for k, v in specs.items()
            if len(v) >= 20]
    return pd.DataFrame(rows).set_index("spec")


def calibrate(df, hed, verbose=True):
    need = {"HP", "Title", "Height", "Width", "Edition", "Medium"}
    if not need <= set(df.columns):                 # 旧 CSV(data_clean)には無い -> 設定値を使う
        if verbose:
            print(f"[calib] 列が無いので推定しない(設定値を使う): {sorted(need - set(df.columns))}")
        return None
    prem = buyer_premium(df)
    pairs = repeat_pairs(df, residuals(df, hed))
    rho = estimate_rho(pairs)
    if "全ペア" not in rho.index:                  # ペアが少なすぎる(過去時点まで) -> h3 の設定値を使う
        if verbose:
            print(f"[calib] リピートセールが {len(pairs)} 組しかないので rho は設定値を使う")
        return {"premium": prem, "rho": None, "rho_table": rho, "pairs": pairs}
    if verbose:
        major = prem[prem["house"].isin(["Christie's", "Sotheby's", "Phillips"])]
        print(f"[calib] 買い手手数料 RP/HP: 大手 {major['rp_hp'].min():.2f}〜{major['rp_hp'].max():.2f}"
              f"(直近 {PREMIUM_SINCE} 年以降)")
        r = rho.loc["全ペア"]
        print(f"[calib] 持続率 rho = {r.rho:.3f}(SE {r.se:.3f}, リピートセール {int(r.n_pairs)} 組 / "
              f"{int(r.n_works)} 作品)、仕様による幅 {rho['rho'].min():.2f}〜{rho['rho'].max():.2f}")
    return {"premium": prem, "rho": float(rho.loc["全ペア", "rho"]), "rho_table": rho, "pairs": pairs}


def sell_cost(calib, house, hp_usd, seller_commission):
    """想定ハウス・ハンマー価格での売却コスト率(RP に対する率)。"""
    t = calib["premium"]
    b = band_of([hp_usd]).iloc[0]
    hit = t[(t["house"] == house) & (t["band"] == b)]
    if hit.empty:
        hit = t[(t["house"] == "Other") & (t["band"] == b)]
    ratio = float(hit["rp_hp"].iloc[0])
    return 1 - (1 - seller_commission) / ratio, ratio
