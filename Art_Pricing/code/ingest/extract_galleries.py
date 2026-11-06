# -*- coding: utf-8 -*-
"""
原本 Excel から、ギャラリーの Tier リストと作家ごとの所属ギャラリーの推移を取り出す
==================================================================================
    python3 code/ingest/extract_galleries.py                     # data/raw/ の最新フォルダ
    python3 code/ingest/extract_galleries.py --local data/raw/2026Q3

読むシート:
    「Museum  Gallery Info」  Tier 1 / Tier 2 のギャラリー名(全ブック共通のリスト)
    「キャリア分析」          年・所属ギャラリー(新しく所属した年に行がある)
出力(data/reference/):
    gallery_tiers.csv    tier, gallery
    gallery_history.csv  artist, year, gallery, tier, tier_sheet, file
        tier はギャラリー名を Tier リストと照合して付け直した値(1 / 2 / 3 = リスト外)。
        シートに書かれた Tier(tier_sheet)はリストと食い違う行がある(例: 村上の Gagosian が 3)ので使わない。
同じ作家のブックが複数ある場合(【全実績】と【キャンバス】)は【全実績】を使う。
"""
import os, sys, re, glob, json, argparse, unicodedata
import pandas as pd
import openpyxl

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths                                      # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S_LIST, S_CAREER = "Museum  Gallery Info", "キャリア分析"
# sheets_config.json の name_map に無い作家名(ファイル名 -> モデルの作家名)
EXTRA_NAMES = {"村上隆": "Takashi Murakami", "ロッカクアヤコ": "Ayako Rokkaku", "塩田千春": "Chiharu Shiota",
               "岡﨑乾二郎": "Kenjiro Okazaki", "Xiaomin Feng": "Feng Xiaomin"}
STOP = {"gallery", "galerie", "galleria", "the", "inc"}


def words(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return [w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP]


def tier_of(name, tiers):
    """ギャラリー名に Tier リストの名前(単語列)が含まれていればその Tier、無ければ 3(リスト外)。"""
    w = " " + " ".join(words(name)) + " "
    hits = [t for t, g in tiers if (" " + " ".join(words(g)) + " ") in w]
    return min(hits) if hits else 3


def artist_of(path, name_map):
    base = re.sub(r"^【[^】]*】", "", os.path.basename(path))
    key = re.split(r"\s*[\(（]", base)[0].strip()
    return name_map.get(key, EXTRA_NAMES.get(key, key))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", default=paths.latest_raw())
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "sheets_config.json"), encoding="utf-8"))
    name_map = cfg.get("name_map", {})

    files = sorted(f for f in glob.glob(os.path.join(a.local, "*.xlsx")) if not os.path.basename(f).startswith("~$"))
    by_artist = {}
    for f in files:                                      # 【全実績】を優先
        art = artist_of(f, name_map)
        if art not in by_artist or "全実績" in os.path.basename(f):
            by_artist[art] = f

    tiers, hist = set(), []
    for art, f in sorted(by_artist.items()):
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        if S_LIST in wb.sheetnames:
            for r in wb[S_LIST].iter_rows(min_row=2, values_only=True):
                if r and r[0] in (1, 2) and len(r) > 2 and r[2]:
                    tiers.add((int(r[0]), str(r[2]).strip()))
        if S_CAREER not in wb.sheetnames:
            print(f"  [skip] キャリア分析が無い: {os.path.basename(f)}"); continue
        rows = list(wb[S_CAREER].iter_rows(values_only=True))
        head = list(rows[1])
        iy, ig, it = head.index("年"), head.index("所属ギャラリー"), head.index("ギャラリーTier")
        for r in rows[2:]:
            if len(r) <= ig or r[ig] in (None, "") or r[iy] is None:
                continue
            for g in re.split(r"[,、/]", str(r[ig])):
                g = re.sub(r"[（(].*?[)）]", "", g).strip()
                if g:
                    hist.append({"artist": art, "year": int(r[iy]), "gallery": g, "tier_sheet": r[it],
                                 "file": os.path.basename(f)})
        wb.close()

    tiers = sorted(tiers)
    for h in hist:
        h["tier"] = tier_of(h["gallery"], tiers)
    pd.DataFrame(tiers, columns=["tier", "gallery"]).to_csv(os.path.join(paths.REF, "gallery_tiers.csv"), index=False)
    out = pd.DataFrame(hist)[["artist", "year", "gallery", "tier", "tier_sheet", "file"]].sort_values(["artist", "year"])
    out.to_csv(os.path.join(paths.REF, "gallery_history.csv"), index=False)
    print(f"[gallery] Tier リスト {len(tiers)} 軒、所属の記録 {len(out)} 行 / {out['artist'].nunique()} 作家"
          f" -> data/reference/gallery_history.csv")
    diff = out[pd.to_numeric(out["tier_sheet"], errors="coerce") != out["tier"]]
    if len(diff):
        print(f"[gallery] シートの Tier とリスト照合の Tier が違う {len(diff)} 行(リスト照合を使う):")
        print(diff[["artist", "year", "gallery", "tier_sheet", "tier"]].to_string(index=False))
    none = sorted(set(by_artist) - set(out["artist"]))
    if none:
        print(f"[gallery] 所属の記録が無い作家(分析から外す): {none}")


if __name__ == "__main__":
    main()
