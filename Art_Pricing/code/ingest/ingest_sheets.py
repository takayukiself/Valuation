# -*- coding: utf-8 -*-
"""
Q3 形式の「Data Sheet」(Google スプレッドシート)を読み、分析用 CSV を data/clean/ に書き出す
==========================================================================================
    python3 code/ingest/ingest_sheets.py                          # sheets_config.json の各シートを API で読む(非公開のまま)
    python3 code/ingest/ingest_sheets.py --local data/raw/2026Q3  # ローカルのフォルダから読む(API 不要)
        フォルダには「ファイル > ダウンロード > Microsoft Excel (.xlsx)」したブック(Data Sheet タブを
        全部読む)か、タブ単位の CSV を置く。ブック内に作家が複数タブあればタブ名で作家を分ける。

その後:  python3 code/run_all.py   (取り込みも含めて一括。data/raw/ の最新フォルダが変わっていれば自動で取り込む)

認証(サービスアカウント):
  1. Google Cloud でプロジェクトを作り「Google Sheets API」を有効化
  2. サービスアカウントを作成し JSON キーをダウンロード -> sheets_config.json の "credentials" にパス
  3. 各スプレッドシートをサービスアカウントのメール(xxx@xxx.iam.gserviceaccount.com)に「閲覧者」で共有

Q3 シートの列(2 行目が見出し):
  落札日, オークション, 開催国, 種別, 素材, EST下値 (USD), EST上値 (USD), RP (USD), HP（USD）,
  サイズ, 単価（HP-USD）, 上値超過率, 落札表現, [Ed.]
金額は全て USD 換算済み。RP = 買い手手数料込み, HP = ハンマープライス。RP=0 は不落札。
"""
import os, re, glob, json, argparse
import numpy as np, pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths                                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "sheets_config.json")
OUT_DIR = paths.CLEAN

# 都市名で入っている開催地を国(地域)名に寄せる
PLACE_MAP = {
    "要確認": "Unknown", "New York": "USA", "Los Angeles": "USA", "Chicago": "USA",
    "London": "UK", "Paris": "France", "Tokyo": "Japan", "Seoul": "South Korea",
    "Taipei": "Taiwan", "Milan": "Italy", "Cologne": "Germany", "Munich": "Germany",
    "Berlin": "Germany", "Vienna": "Austria", "Zurich": "Switzerland", "Geneva": "Switzerland",
    "Beijing": "China", "Shanghai": "China", "Amsterdam": "Netherlands", "Stockholm": "Sweden",
    "Sydney": "Australia", "Melbourne": "Australia", "Singapore": "Singapore",
}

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

WORKSHEET_PREFIX = "Data Sheet"          # タブ名が "Data Sheet ▶︎" 等でも前方一致で拾う

Q3_COLS = {                              # Q3 列名 -> 分析用列名
    "落札日": "Auction_date", "オークション": "Auction_house", "開催国": "Auction_place",
    "種別": "Medium", "素材": "Material", "EST下値 (USD)": "Est_low", "EST上値 (USD)": "Est_high",
    "RP (USD)": "RP", "HP（USD）": "HP", "サイズ": "Size", "落札表現": "Result_vs_est", "Ed.": "Edition",
}
MEDIUM_MAP = {"Painting": "Painting", "Prints & Graphic Art": "Print", "Works on Paper": "Work on Paper",
              "Sculpture": "Sculpture", "Others": "Other"}
OUT_COLS = ["Artist", "Motif", "Medium", "Material", "Auction_date", "Auction_house", "Auction_place",
            "Est_low", "Est_high", "RP", "HP", "Currency", "Currency_imputed", "Size", "Number",
            "Edition", "Result_vs_est"]


def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------- 読み込み(API / ローカル CSV) ----------------
def _to_frame(rows):
    """シートの全セル(list of list)から、'落札日' を含む行を見出しとして DataFrame に。"""
    hdr = next((i for i, r in enumerate(rows) if "落札日" in [c.strip() for c in r]), None)
    if hdr is None:
        raise ValueError("見出し行(落札日 を含む行)が見つからない")
    head = [c.strip() for c in rows[hdr]]
    body = [r + [""] * (len(head) - len(r)) for r in rows[hdr + 1:]]
    df = pd.DataFrame([r[:len(head)] for r in body], columns=head)
    return df.loc[:, [c for c in df.columns if c]].replace({"": np.nan})


def read_api(cfg):
    import gspread
    cred = os.path.expanduser(cfg["credentials"])
    gc = gspread.service_account(filename=cred)
    for s in cfg["sheets"]:
        ref = s["spreadsheet"]
        sh = gc.open_by_url(ref) if ref.startswith("http") else gc.open_by_key(ref)
        want = s.get("worksheet", WORKSHEET_PREFIX)
        ws = next((w for w in sh.worksheets() if w.title.strip().startswith(want)), None)
        if ws is None:
            print(f"  [{s['artist']}] '{want}' で始まるタブが無い: {[w.title for w in sh.worksheets()]}")
            continue
        yield s["artist"], _to_frame(ws.get_all_values())


def _jp_name(base):
    """「加賀温 (2026_09) - Data Sheet ▶︎.csv」「白髪一雄(2026_09).xlsx」-> 作家名"""
    return re.split(r"\s*[\(（]|\s+-\s+|\.(?:csv|xlsx|xlsm)$", base)[0].strip()


def _cell(v):
    """xlsx のセル値を CSV 書き出しと同じ文字列表現に(日付は Y/M/D、整数の float は整数)。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    if isinstance(v, (pd.Timestamp, __import__("datetime").datetime)):
        return f"{v.year}/{v.month}/{v.day}"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def read_local(folder, name_map):
    """フォルダ内の (a) Google スプレッドシートから「ダウンロード > Microsoft Excel」した .xlsx
    (Data Sheet で始まるタブを全部読む)と (b) タブ単位で書き出した .csv の両方を読む。"""
    for f in sorted(glob.glob(os.path.join(folder, "*"))):
        base = os.path.basename(f)
        if base.startswith(("~$", ".")):
            continue
        if base.endswith((".xlsx", ".xlsm")):
            book = pd.read_excel(f, sheet_name=None, header=None, dtype=object)
            tabs = [t for t in book if t.strip().startswith(WORKSHEET_PREFIX)]
            if not tabs:
                print(f"  skip(Data Sheet タブが無い): {base}  タブ={list(book)}")
            for t in tabs:
                # 1 ブック 1 作家ならファイル名、複数作家ならタブ名の Data Sheet 以降を作家名に
                key = _jp_name(base) if len(tabs) == 1 else t.strip()[len(WORKSHEET_PREFIX):].strip(" ▶︎-_")
                rows = [[_cell(v) for v in r] for r in book[t].itertuples(index=False)]
                yield name_map.get(key, key), _to_frame(rows)
        elif base.endswith(".csv"):
            if WORKSHEET_PREFIX not in base:             # 作家Tier判定 などのタブは対象外
                print(f"  skip(Data Sheet ではない): {base}")
                continue
            rows = pd.read_csv(f, header=None, dtype=str, keep_default_na=False).values.tolist()
            key = _jp_name(base)
            yield name_map.get(key, key), _to_frame(rows)


# ---------------- 整形 ----------------
def normalize(artist, raw):
    miss = [c for c in ["落札日", "RP (USD)"] if c not in raw.columns]
    if miss:
        raise ValueError(f"必須列が無い: {miss}")
    d = raw.rename(columns=Q3_COLS)
    d = d[d["Auction_date"].notna() | d["RP"].notna()].copy()
    out = pd.DataFrame(index=d.index)
    out["Artist"] = artist
    out["Motif"] = np.nan                                 # 今後シートに列が来たらここで取り込む
    out["Medium"] = d["Medium"].map(lambda v: MEDIUM_MAP.get(v, v) if pd.notna(v) else "Unknown")
    out["Material"] = d.get("Material")
    dates = d["Auction_date"].map(parse_date)
    bad = d.loc[dates.isna() & d["Auction_date"].notna(), "Auction_date"]
    if len(bad):
        print(f"  [{artist}] 日付を解釈できない {len(bad)} 行: {bad.head(3).tolist()}")
    out["Auction_date"] = pd.to_datetime(dates).dt.strftime("%Y-%m-%d")
    out["Auction_house"] = d["Auction_house"].str.strip()
    out["Auction_place"] = (d["Auction_place"].str.strip()
                            .replace({**PLACE_MAP, "The Market": "Unknown"}).fillna("Unknown"))
    for c in ["Est_low", "Est_high", "RP", "HP", "Size"]:
        out[c] = num(d[c]) if c in d else np.nan
    out["Currency"] = "USD"
    out["Currency_imputed"] = False
    out["Number"] = 1.0
    out["Edition"] = d.get("Edition")
    out["Result_vs_est"] = d.get("Result_vs_est")
    unknown = sorted(set(out["Medium"]) - set(MEDIUM_MAP.values()) - {"Unknown"})
    if unknown:
        print(f"  [{artist}] MEDIUM_MAP 未登録の種別: {unknown}")
    return out[OUT_COLS].reset_index(drop=True)


# ============================================================
#  Mutual Art Raw Data タブ(作品明細)— 既定のソース
# ============================================================
RAW_TAB = "Mutual Art Raw Data"
SKIP_BOOK = "【キャンバス】"               # 【全実績】と重複するキャンバス限定ブックは読まない
RAW_MEDIUM_MAP = {**MEDIUM_MAP, "Textile": "Textile", "Installation Art": "Other", "要確認": "Unknown"}
RAW_OUT_COLS = OUT_COLS + ["Title", "Creation_year", "Creation_year_approx", "Height", "Width", "Depth",
                           "Signed", "Est_currency", "Auction_city", "Image_url", "Lot_url"]


def parse_creation_year(v):
    """'2016' '2016.0' 'ca. 1980' '2019 - 2022' '1960s' -> (年, 概算フラグ)。2 桁年・世紀表記は NaN。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan, False
    s = re.sub(r"\s+", " ", str(v)).split(" , ")[0].strip()      # '2000 , 2000 , 2000' -> '2000'
    approx = bool(re.search(r"ca\.|circa|s\b|-", s))
    yrs = [int(y) for y in re.findall(r"(?<!\d)(1[6-9]\d{2}|20\d{2})(?!\d)", s)]
    if not yrs:
        return np.nan, False
    y = float(np.mean(yrs[:2]))                                   # 範囲は中点
    if re.search(r"\d{4}s", s):                                   # 年代表記は +5
        y += 5
    return y, approx


def read_raw_local(folder):
    """フォルダ内の .xlsx から Mutual Art Raw Data タブだけを読む(人間判定=True の行)。"""
    import openpyxl, unicodedata
    for f in sorted(glob.glob(os.path.join(folder, "*.xlsx"))):
        base = unicodedata.normalize("NFC", os.path.basename(f))
        if base.startswith(("~$", ".")) or SKIP_BOOK in base:
            if SKIP_BOOK in base:
                print(f"  skip(全実績と重複): {base}")
            continue
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        if RAW_TAB not in wb.sheetnames:
            print(f"  skip({RAW_TAB} タブが無い): {base}")
            wb.close(); continue
        rows = [list(r) for r in wb[RAW_TAB].iter_rows(values_only=True)]
        wb.close()
        head = [str(h).strip() if h is not None else "" for h in rows[0]]
        df = pd.DataFrame([(r + [None] * len(head))[:len(head)] for r in rows[1:]], columns=head)
        df = df.loc[:, [c for c in df.columns if c]]
        df = df[df["作家名"].notna()]
        yield base, df


def normalize_raw(raw, name_map):
    n_all = len(raw)
    raw = raw[raw["人間判定"] == True].copy()                     # 真贋疑い・対象外ハウス・取り下げ等を除外
    artist = str(raw["作家名"].mode().iat[0]).strip()
    artist = name_map.get(artist, artist)
    out = pd.DataFrame(index=raw.index)
    out["Artist"] = artist
    out["Motif"] = raw.get("モチーフ")
    out["Medium"] = raw["技法_大分類"].map(lambda v: RAW_MEDIUM_MAP.get(str(v).strip(), str(v).strip())
                                        if pd.notna(v) else "Unknown")
    out["Material"] = raw.get("技法")
    sd = raw["Sales Date"].map(lambda v: f"{v.year}/{v.month}/{v.day}" if hasattr(v, "year") else v)
    out["Auction_date"] = pd.to_datetime(sd.map(parse_date)).dt.strftime("%Y-%m-%d")
    out["Auction_house"] = raw["Auction Venue"].astype(str).str.strip()
    out["Auction_place"] = (raw["Auction Country"].astype(str).str.strip()
                            .replace({**PLACE_MAP, "The Market": "Unknown", "None": "Unknown"}))
    out["Auction_city"] = raw.get("Auction Place")
    for dst, src in [("Est_low", "Est.(下値)USD"), ("Est_high", "Est.(上値)USD"),
                     ("RP", "Realized Price(USD)"), ("HP", "Hammer Price(USD)"),
                     ("Height", "縦(cm)"), ("Width", "横(cm)"), ("Depth", "奥(cm)"), ("Edition", "ed.")]:
        out[dst] = num(raw[src]) if src in raw else np.nan
    out["Size"] = out[["Height", "Width"]].max(axis=1)           # 従来の「最大辺」と互換
    cy = raw["制作年"].map(parse_creation_year)
    out["Creation_year"] = cy.map(lambda t: t[0])
    out["Creation_year_approx"] = cy.map(lambda t: t[1])
    out["Title"] = raw.get("作品名")
    out["Signed"] = raw.get("サイン").notna() if "サイン" in raw else np.nan
    out["Est_currency"] = raw.get("Est.通貨")
    out["Currency"] = "USD"; out["Currency_imputed"] = False; out["Number"] = 1.0
    out["Result_vs_est"] = raw.get("Est. Perf.")
    out["Image_url"] = raw.get("画像URL"); out["Lot_url"] = raw.get("作品ページURL")
    unknown = sorted(set(out["Medium"]) - set(RAW_MEDIUM_MAP.values()))
    if unknown:
        print(f"  [{artist}] 未登録の技法_大分類 -> そのまま: {unknown[:5]}")
    stats = {"rows_raw": n_all, "kept_human_true": len(out),
             "creation_year_fill": round(float(out["Creation_year"].notna().mean()), 2)}
    return artist, out[RAW_OUT_COLS].reset_index(drop=True), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="API ではなくこのフォルダの .xlsx / CSV を読む")
    ap.add_argument("--source", choices=["raw", "datasheet"], default="raw",
                    help="raw: Mutual Art Raw Data の人間判定=True(既定) / datasheet: Data Sheet タブ")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()

    cfg = load_config(a.config)
    os.makedirs(a.out, exist_ok=True)
    if a.source == "raw":
        if not a.local:
            raise SystemExit("--source raw は現状 --local(xlsx フォルダ)のみ対応")
        for old in glob.glob(os.path.join(a.out, "*.csv")):      # 前回の出力を入れ替え
            os.remove(old)
        summ = []
        for base, raw in read_raw_local(a.local):
            artist, d, st = normalize_raw(raw, cfg.get("name_map", {}))
            d.to_csv(os.path.join(a.out, f"{artist}.csv"), index=False)
            sold = d["RP"] > 0
            summ.append({"artist": artist, **st, "sold": int(sold.sum()),
                         "first": d["Auction_date"].min(), "last": d["Auction_date"].max()})
        print(pd.DataFrame(summ).to_string(index=False))
        print(f"\n[out] {a.out}/ に {len(summ)} 作家  ->  python3 code/run_all.py")
        return

    src = read_local(a.local, cfg.get("name_map", {})) if a.local else read_api(cfg)
    summ = []
    for artist, raw in src:
        d = normalize(artist, raw)
        d.to_csv(os.path.join(a.out, f"{artist}.csv"), index=False)
        sold = d["RP"] > 0
        summ.append({"artist": artist, "rows": len(d), "sold": int(sold.sum()),
                     "first": d["Auction_date"].min(), "last": d["Auction_date"].max(),
                     "buyer_premium_med": float((d.loc[sold, "RP"] / d.loc[sold, "HP"]).median() - 1)})
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(f"\n[out] {a.out}/ に {len(summ)} 作家  ->  python3 code/run_all.py")


if __name__ == "__main__":
    main()
