# -*- coding: utf-8 -*-
"""
data/ の生 CSV を分析しやすい形に整形して data_clean/ に書き出す(data/ は変更しない)
===================================================================================
 - ヘッダ行を先頭に、空の先頭列・完全空行を除去
 - Auction_date: 'Y/M/D' と 'M/D/Y' の混在を ISO 'YYYY-MM-DD' に統一
 - Currency: 空欄は USD とみなす(Currency_imputed=True で追跡可能に)
   ただし現地通貨のまま入っている作家(MULTI_CCY_ARTISTS)の空欄落札行は除外し
   data_clean/_excluded_currency.csv に退避
 - Medium: 全作家で英語ラベルに統一(MEDIUM_MAP)。Auction_place の '要確認' も 'Unknown'
 - Artist: ファイル名(「名前 苗字」)に統一。Auction_place: 都市名を国名に(PLACE_MAP)
 - 数値列(Est_low/Est_high/RP/Size/Number)は桁区切りを外して数値に
 - USD とみなした行のうち、作家内の簡易ヘドニックから飛び抜けて高い/低いものを
   data_clean/_flags_usd_assumed.csv に出力(目視確認用)
"""
import os, re, glob
import numpy as np, pandas as pd
import statsmodels.formula.api as smf

SRC_DIR, DST_DIR = "data", "data_clean"
FLAG_Z = 3.5                      # 頑健 z(MAD 基準)の閾値

MEDIUM_MAP = {
    "版画": "Print", "Prints & Graphic Art": "Print",
    "キャンバス": "Painting", "Painting": "Painting",
    "紙": "Work on Paper", "Works on Paper": "Work on Paper",
    "立体": "Sculpture", "Sculpture": "Sculpture",
    "その他": "Other", "Others": "Other",
    "ダンボール": "Cardboard",
    "写真": "Photography", "セラミック": "Ceramic", "デザイン": "Design",
    "テキスタイル": "Textile", "Textile": "Textile",
    "ミクストメディア/立体": "Mixed Media", "デジタル": "Digital",
    "要確認": "Unknown",
}
# 都市名で入っている開催地を国(地域)名に寄せる
PLACE_MAP = {
    "要確認": "Unknown", "New York": "USA", "Los Angeles": "USA", "Chicago": "USA",
    "London": "UK", "Paris": "France", "Tokyo": "Japan", "Seoul": "South Korea",
    "Taipei": "Taiwan", "Milan": "Italy", "Cologne": "Germany", "Munich": "Germany",
    "Berlin": "Germany", "Vienna": "Austria", "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Beijing": "China", "Shanghai": "China", "Amsterdam": "Netherlands", "Stockholm": "Sweden",
    "Sydney": "Australia", "Melbourne": "Australia", "Singapore": "Singapore",
}
# フラグ判定用の近似レート(1通貨あたり USD)。整形後 CSV には元通貨のまま残す
FX_APPROX = {"USD": 1.0, "JPY": 1/150, "EUR": 1.08, "GBP": 1.27, "HKD": 0.128,
             "CNY": 0.14, "KRW": 0.00075, "TWD": 0.031, "SGD": 0.74, "CAD": 0.73,
             "CHF": 1.12, "AUD": 0.66, "MXN": 0.055, "SEK": 0.095, "PHP": 0.018,
             "NZD": 0.60, "MYR": 0.22, "ZAR": 0.055, "PLN": 0.25, "INR": 0.012, "DKK": 0.145}
# 元データが現地通貨のまま入っている作家。通貨空欄を USD とみなせないので、落札行は除外する
# (Kusama: León Gallery=PHP, Seoul Auction=KRW と推定される 10 行)
MULTI_CCY_ARTISTS = {"Yayoi Kusama"}
NUM_COLS = ["Est_low", "Est_high", "RP", "Size", "Number"]
COLS = ["Artist", "Motif", "Medium", "Auction_date", "Auction_house", "Auction_place",
        "Est_low", "Est_high", "RP", "Currency", "Currency_imputed", "Size", "Number"]


def detect_header(path, scan=15):
    probe = pd.read_csv(path, header=None, nrows=scan, dtype=str)
    for i in range(len(probe)):
        if {"RP", "Auction_date"} <= {str(v).strip() for v in probe.iloc[i]}:
            return i
    raise ValueError(f"header not found: {path}")


def parse_date(v):
    """'2026/4/10' -> Y/M/D, '6/25/2026' -> M/D/Y(全ファイルで先頭>12 の例が無いことを確認済み)。"""
    if pd.isna(v):
        return pd.NaT
    v = str(v).strip()
    if m := re.fullmatch(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", v):
        y, mo, d = map(int, m.groups())
    elif m := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", v):
        mo, d, y = map(int, m.groups())
    else:
        return pd.NaT
    try:
        return pd.Timestamp(year=y, month=mo, day=d)
    except ValueError:
        return pd.NaT


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(),
                         errors="coerce")


def clean_one(path):
    raw = pd.read_csv(path, header=detect_header(path), dtype=str)
    raw = raw.loc[:, ~raw.columns.astype(str).str.startswith("Unnamed")]
    raw.columns = [c.strip() for c in raw.columns]
    raw = raw.apply(lambda s: s.str.strip())
    # 日付も価格も無い行は空行扱い(invader 末尾の Medium だけの行など)
    raw = raw[raw["Auction_date"].notna() | raw["RP"].notna()].copy()

    d = pd.DataFrame(index=raw.index)
    name = os.path.splitext(os.path.basename(path))[0]
    d["Artist"] = name                      # 列の値は表記揺れ('Ayaka Rokkaku','絨毯' 等)があるのでファイル名を正とする
    d["Motif"] = raw["Motif"]
    d["Medium"] = raw["Medium"].map(lambda v: MEDIUM_MAP.get(v, v) if pd.notna(v) else "Unknown")
    dates = raw["Auction_date"].map(parse_date)
    bad = raw.loc[dates.isna() & raw["Auction_date"].notna(), "Auction_date"]
    if len(bad):
        print(f"  [{name}] 日付を解釈できない {len(bad)} 行: {bad.head(3).tolist()}")
    d["Auction_date"] = pd.to_datetime(dates).dt.strftime("%Y-%m-%d")
    d["Auction_house"] = raw["Auction_house"]
    d["Auction_place"] = raw["Auction_place"].replace(PLACE_MAP).fillna("Unknown")
    for c in NUM_COLS:
        d[c] = num(raw[c]) if c in raw else np.nan
    ccy = raw["Currency"].str.upper()
    d["Currency_imputed"] = ccy.isna()
    d["Currency"] = ccy.fillna("USD")
    unmapped = sorted(set(d["Medium"]) - set(MEDIUM_MAP.values()) - {"Unknown"})
    if unmapped:
        print(f"  [{name}] MEDIUM_MAP 未登録: {unmapped}")
    return name, d[COLS].reset_index(drop=True)


def flag_usd_assumed(name, d):
    """作家内で log(USD価格) ~ Medium + log(Size) + 年 を回し、USD とみなした行の外れを返す。"""
    if not d["Currency_imputed"].any():
        return None
    s = d.copy()
    s["rp_usd"] = s["RP"] * s["Currency"].map(FX_APPROX)
    s["year"] = s["Auction_date"].str[:4]
    s = s[(s["rp_usd"] > 0) & s["year"].notna()].copy()
    s["lp"] = np.log(s["rp_usd"])
    s["ls"] = np.log(s["Size"].where(s["Size"] > 0).fillna(s["Size"].median()))
    if len(s) < 30:
        return None
    fit = smf.ols("lp ~ C(Medium) + ls + C(year)", data=s).fit()
    r = fit.resid
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    s["expected_usd"] = np.exp(fit.fittedvalues)
    s["ratio_to_expected"] = s["rp_usd"] / s["expected_usd"]
    s["robust_z"] = (r - np.median(r)) / mad
    out = s[s["Currency_imputed"] & (s["robust_z"].abs() > FLAG_Z)]
    return out[["Artist", "Auction_date", "Auction_house", "Auction_place", "Medium",
                "Size", "Est_low", "Est_high", "RP", "expected_usd", "ratio_to_expected",
                "robust_z"]]


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    flags, summ, excluded = [], [], []
    for f in sorted(glob.glob(os.path.join(SRC_DIR, "*.csv"))):
        name, d = clean_one(f)
        n_excl = 0
        if name in MULTI_CCY_ARTISTS:
            bad = d["Currency_imputed"] & (d["RP"] > 0)
            excluded.append(d[bad]); n_excl = int(bad.sum())
            d = d[~bad].reset_index(drop=True)
        d.to_csv(os.path.join(DST_DIR, os.path.basename(f)), index=False)
        fl = flag_usd_assumed(name, d)
        if fl is not None and len(fl):
            flags.append(fl)
        summ.append({"file": os.path.basename(f), "rows": len(d),
                     "usd_imputed": int(d["Currency_imputed"].sum()),
                     "date_na": int(d["Auction_date"].isna().sum()),
                     "flagged": 0 if fl is None else len(fl), "ccy_excluded": n_excl})
    print(pd.DataFrame(summ).to_string(index=False))
    if excluded:
        ex = pd.concat(excluded)
        ex.to_csv(os.path.join(DST_DIR, "_excluded_currency.csv"), index=False)
        print(f"\n[exclude] 通貨不明で除外 {len(ex)} 行 -> {DST_DIR}/_excluded_currency.csv")
    if flags:
        fl = pd.concat(flags).sort_values("robust_z", key=np.abs, ascending=False)
        fl.to_csv(os.path.join(DST_DIR, "_flags_usd_assumed.csv"), index=False)
        print(f"\n[flag] USD とみなした行で外れ {len(fl)} 件 -> {DST_DIR}/_flags_usd_assumed.csv")


if __name__ == "__main__":
    main()
