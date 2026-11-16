# -*- coding: utf-8 -*-
"""
入力ブック(Excel 1 冊)から、社内資料 2 種と顧客向け提案書を作る
==============================================================
    python3 code/proposal/make_documents.py --init   # data/proposal_input/入力ブック.xlsx を作る(既にあれば作らない)
    python3 code/proposal/make_documents.py          # ブックの内容から資料を作る

事業の前提: 自社がオークション・ギャラリー等から作品を仕入れて保有し、顧客に運用商品として販売する。
    顧客の支払額 = 提示価格 x (1 + 顧客の購入手数料 9%)
    顧客の手取り = 売却時の市場価格 x (1 - 顧客の売却手数料 9%)   (自社・別の顧客・オークションのどれでも同じ)
    市場価格 = 設定シートの「基準市場」(ハウス・開催地)でのオークション落札価格(買い手手数料込み)相当

入力ブックのシート(作品の属性は「作品台帳」に 1 回だけ書き、他のシートは作品 ID で参照する):
    作品台帳    作品 ID・作家・タイトル・種別・縦横・制作年・エディション数・画像ファイル・メモ
    仕入れ候補  作品 ID・仕入れ先の種類・仕入れ先・開催地・セール日・通貨・エスティメート・仕入れ価格
                -> 社内/仕入れ判断/<作品ID>.pdf
    在庫        作品 ID・取得日・取得原価(円)・顧客名・提示価格(円)
                -> 社内/価格設定/<作品ID>.pdf(提示価格を決めるための補助資料)
                -> 顧客提案/<作品ID>_<顧客名>/proposal.pdf(提示価格と顧客名がある行だけ)
    設定        為替・手数料・推奨基準・保有年数・基準市場・諸経費率・目標粗利率
    選択肢      プルダウンの候補(モデルにある作家・種別・ハウス・開催地)

出力: results/<最新の日時>/社内/仕入れ判断/、社内/価格設定/、顧客提案/、一覧.csv
社内資料には取得原価・粗利が載るので、顧客には渡さない(顧客提案のフォルダとは分けてある)。
"""
import os, sys, re, argparse, datetime
from types import SimpleNamespace
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                     # noqa: E402
import h3, calibrate                             # noqa: E402
import make_proposal as mp                       # noqa: E402  (顧客向け提案書・共通の部品)
from make_proposal import (para, draw, kv_table, FONT, INK, MUTED, RULE, FILL,    # noqa: E402
                           VERDICT_COLOR, C_SERIES, C_MUTED, C_GRID, C_TEXT2, C_BE)

BOOK = os.path.join(paths.PROPOSAL_IN, "入力ブック.xlsx")
IMAGES = os.path.join(paths.PROPOSAL_IN, "images")
S_WORKS, S_BUY, S_STOCK, S_SET, S_LISTS = "作品台帳", "仕入れ候補", "在庫", "設定", "選択肢"
SOURCE_KINDS = ["オークション", "ギャラリー", "個人・その他"]
CURRENCIES = ["USD", "JPY", "HKD", "GBP", "EUR", "CNY", "KRW", "TWD", "SGD", "CHF", "AUD"]
OK_MARKS = {"○", "〇", "o", "O", "1", "TRUE", "True"}

# (見出し, 説明, 列幅)
COLS = {
    S_WORKS: [("作品ID", "A0001 のように重複しない番号", 9), ("作家", "プルダウン", 20), ("タイトル", "", 26),
              ("種別", "プルダウン", 13), ("縦 cm", "", 7), ("横 cm", "", 7), ("制作年", "不明なら空欄(評価が下がることがある)", 9),
              ("エディション数", "一点物は空欄。版画・立体は必ず", 10), ("画像ファイル", "images/ に置いたファイル名", 18),
              ("メモ", "状態・来歴など(評価には使わない)", 30)],
    S_BUY: [("作成", "○ を付けた行だけ作る(全行空欄なら全行)", 6), ("作品ID", "作品台帳の ID", 9),
            ("仕入れ先の種類", "プルダウン", 12), ("仕入れ先", "ハウス名はプルダウン。ギャラリー名は自由入力", 22),
            ("開催地", "プルダウン(オークションのみ)", 11), ("セール日", "", 11), ("通貨", "プルダウン", 7),
            ("エスティメート下限", "ハンマー価格(手数料抜き)", 13), ("エスティメート上限", "", 13),
            ("仕入れ価格", "ギャラリー・個人の提示額。オークションなら空欄", 12)],
    S_STOCK: [("作成", "○ を付けた行だけ作る(全行空欄なら全行)", 6), ("作品ID", "作品台帳の ID", 9),
              ("取得日", "", 11), ("取得原価(円)", "仕入れ価格+手数料+諸経費。空欄なら粗利を出さない", 14),
              ("顧客名", "顧客向け提案書を作るときだけ", 14), ("提示価格(円)", "顧客向け提案書を作るときだけ(手数料抜き)", 14)],
}
SETTINGS = [
    ("為替レート(円/USD)", 150, "円表示に使う一律のレート"),
    ("顧客の購入手数料", 0.09, "提示価格に上乗せする率"),
    ("顧客の売却手数料", 0.09, "売却時の市場価格から差し引く率(自社・別の顧客・オークションのどれでも同じ)"),
    ("推奨基準(元本確保確率)", 0.6, "顧客が保有年数後に元本を確保できる確率がこの値になる価格を『提示価格の上限目安』とする"),
    ("保有年数", 5, "年"),
    ("要求収益率(年)", 0.0, "0 なら元本確保。例 0.03 = 年 3% を上回る確率"),
    ("持続率ρ", 0.0, "提示価格と市場価格の差のうち売却時まで残る割合。自社が決める提示価格は作品の出来の情報を"
                    "含まないので 0(提示価格に関係なく、売却時の市場価格は作品の属性から推定する)"),
    ("基準市場のハウス", "Christie's", "顧客向けの市場価格をどのオークション相当で測るか"),
    ("基準市場の開催地", "USA", ""),
    ("仕入れ諸経費率", 0.0, "輸送・保険・修復など。取得原価 = 仕入れ価格(手数料込み) x (1 + この率)"),
    ("目標粗利率", 0.2, "入札上限の計算に使う。粗利 ÷ 顧客の支払額"),
    ("社名", "Art_Pricing", "資料のヘッダーに表示"),
]


# ---------------- 入力ブック ----------------
def init_book(model, path=BOOK):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter as L

    head, note = Font(bold=True), Font(color="6B6A66", size=9)
    fill = PatternFill("solid", fgColor="F3F2EE")
    wb = Workbook(); wb.remove(wb.active)
    sheets = {}
    for name, cols in COLS.items():
        ws = wb.create_sheet(name); sheets[name] = ws
        for j, (h, d, w) in enumerate(cols, 1):
            ws.cell(1, j, h).font = head; ws.cell(1, j).fill = fill
            c = ws.cell(2, j, d); c.font = note; c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.column_dimensions[L(j)].width = w
        ws.row_dimensions[2].height = 40
        ws.freeze_panes = "A3"
    # 記入例(消して使う)
    sheets[S_WORKS].append(["A0001", "Yayoi Kusama", "記入例(この行は消して使う)", "Painting", 100, 80, 1995, None, "", ""])
    sheets[S_BUY].append(["○", "A0001", "オークション", "Christie's", "Hong Kong", "2026-11-28", "HKD", 8_000_000, 12_000_000, None])
    sheets[S_STOCK].append(["○", "A0001", "2026-11-28", 230_000_000, "記入例", 250_000_000])

    st = wb.create_sheet(S_SET)
    for j, (h, w) in enumerate([("項目", 28), ("値", 14), ("説明", 70)], 1):
        st.cell(1, j, h).font = head; st.cell(1, j).fill = fill; st.column_dimensions[L(j)].width = w
    for i, (k, v, d) in enumerate(SETTINGS, 2):
        st.cell(i, 1, k); st.cell(i, 2, v); st.cell(i, 3, d).font = note

    ch = mp.model_choices(model)
    lists = {"作家": ch["作家"], "種別": ch["種別"], "ハウス": ch["ハウス"], "開催地": ch["開催地"],
             "仕入れ先の種類": SOURCE_KINDS, "通貨": CURRENCIES}
    wl = wb.create_sheet(S_LISTS); ref = {}
    for j, (k, vals) in enumerate(lists.items(), 1):
        wl.cell(1, j, k).font = head
        for i, v in enumerate(vals, 2):
            wl.cell(i, j, v)
        wl.column_dimensions[L(j)].width = 22
        ref[k] = f"'{S_LISTS}'!${L(j)}$2:${L(j)}${len(vals) + 1}"
    ref["作品ID"] = f"'{S_WORKS}'!$A$3:$A$2000"

    def dv(sheet, col, key, strict=True):
        j = [h for h, _, _ in COLS[sheet]].index(col) + 1
        v = DataValidation(type="list", formula1=ref[key], allow_blank=True, errorStyle="stop" if strict else "warning",
                           error="一覧から選んでください" if strict else "一覧に無い名前は Other として評価されます")
        sheets[sheet].add_data_validation(v); v.add(f"{L(j)}3:{L(j)}2000")
    dv(S_WORKS, "作家", "作家"); dv(S_WORKS, "種別", "種別")
    dv(S_BUY, "作品ID", "作品ID"); dv(S_BUY, "仕入れ先の種類", "仕入れ先の種類")
    dv(S_BUY, "仕入れ先", "ハウス", strict=False); dv(S_BUY, "開催地", "開催地", strict=False)
    dv(S_BUY, "通貨", "通貨"); dv(S_STOCK, "作品ID", "作品ID")
    wb.save(path)


def _num(v):
    return mp._num(v)


def _str(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "" else str(v).strip()


def _read(path, sheet):
    df = pd.read_excel(path, sheet_name=sheet, header=0, skiprows=[1], dtype=object)
    df["_row"] = df.index + 3                                    # Excel の行番号(見出し + 説明行)
    return df


def _selected(df):
    df = df[df["作品ID"].notna()]
    if "作成" in df and df["作成"].notna().any():
        df = df[df["作成"].astype(str).str.strip().isin(OK_MARKS)]
    return df


def read_book(model, path=BOOK):
    if not os.path.exists(path):
        raise SystemExit(f"{path} が無い。先に python3 code/proposal/make_documents.py --init で作る。")
    st = pd.read_excel(path, sheet_name=S_SET, header=0)
    cfg = {k: v for k, v in zip(st["項目"], st["値"])}
    get = lambda k, d: d if pd.isna(cfg.get(k, np.nan)) else cfg[k]
    s = SimpleNamespace(
        fx=float(get("為替レート(円/USD)", 150)), buy_cost=float(get("顧客の購入手数料", 0.09)),
        sell_cost=float(get("顧客の売却手数料", 0.09)), target_prob=float(get("推奨基準(元本確保確率)", 0.6)),
        horizon=int(get("保有年数", 5)), r=float(get("要求収益率(年)", 0.0)), rho=_num(cfg.get("持続率ρ")) or 0.0,
        house=str(get("基準市場のハウス", "Christie's")), place=str(get("基準市場の開催地", "USA")),
        expense=float(get("仕入れ諸経費率", 0.0)), margin=float(get("目標粗利率", 0.2)),
        company=str(get("社名", "Art_Pricing")))

    ch = mp.model_choices(model)
    arts = {x.lower(): x for x in ch["作家"]}
    works, errors = {}, []
    for _, r in _read(path, S_WORKS).iterrows():
        wid = _str(r["作品ID"])
        if not wid:
            continue
        err = lambda t: errors.append(f"作品台帳 {r['_row']} 行目({wid}): {t}")
        artist = arts.get(str(r["作家"]).strip().lower()) if _str(r["作家"]) else None
        medium = _str(r["種別"]) or "Painting"
        h_cm, w_cm = _num(r["縦 cm"]), _num(r["横 cm"])
        if not artist:
            err(f"モデルに無い作家『{r['作家']}』"); continue
        if medium not in ch["種別"]:
            err(f"種別『{medium}』は一覧に無い"); continue
        if not (h_cm or w_cm):
            err("縦・横のどちらかが必要"); continue
        img = _str(r["画像ファイル"]); img_path = os.path.join(IMAGES, img) if img else None
        warn = []
        if img_path and not os.path.exists(img_path):
            warn.append(f"画像 {img} が images/ に無いので枠だけ出す"); img_path = None
        if _num(r["制作年"]) is None:
            warn.append("制作年が空欄(記録の無い作品の平均水準で評価)")
        works[wid] = SimpleNamespace(id=wid, artist=artist, title=_str(r["タイトル"]), medium=medium,
                                     height_cm=h_cm, width_cm=w_cm, size=max(v for v in (h_cm, w_cm) if v),
                                     creation_year=_num(r["制作年"]), edition=_num(r["エディション数"]),
                                     image=img_path, memo=_str(r["メモ"]), warn=warn)

    def work_of(r, sheet):
        wid = _str(r["作品ID"])
        if wid not in works:
            errors.append(f"{sheet} {r['_row']} 行目: 作品 ID『{wid}』が作品台帳に無い(か入力エラー)")
            return None
        return works[wid]

    buys = []
    for _, r in _selected(_read(path, S_BUY)).iterrows():
        w = work_of(r, S_BUY)
        if w is None:
            continue
        kind = _str(r["仕入れ先の種類"]) or "オークション"
        ccy = (_str(r["通貨"]) or "USD").upper()
        b = SimpleNamespace(row=r["_row"], work=w, kind=kind, source=_str(r["仕入れ先"]) or "",
                            place=_str(r["開催地"]) or s.place, date=_str(r["セール日"]), ccy=ccy,
                            est_lo=_num(r["エスティメート下限"]), est_hi=_num(r["エスティメート上限"]),
                            price=_num(r["仕入れ価格"]), warn=[])
        if kind == "オークション" and not (b.est_lo or b.est_hi):
            b.warn.append("エスティメートが空欄なので入札上限だけ出す")
        if kind != "オークション" and not b.price:
            b.warn.append("仕入れ価格が空欄なので、仕入れ価格の上限だけ出す")
        buys.append(b)

    stocks = []
    for _, r in _selected(_read(path, S_STOCK)).iterrows():
        w = work_of(r, S_STOCK)
        if w is None:
            continue
        cost = _num(r["取得原価(円)"]); price = _num(r["提示価格(円)"])
        stocks.append(SimpleNamespace(row=r["_row"], work=w, date=_str(r["取得日"]),
                                      cost=cost / s.fx if cost else None, client=_str(r["顧客名"]),
                                      price=price / s.fx if price else None, warn=[]))
    return s, works, buys, stocks, errors


# ---------------- 計算 ----------------
def to_usd(v, ccy, s, year):
    if v is None:
        return None
    if ccy == "JPY":
        return v / s.fx                                           # 円は設定シートのレートでそろえる
    return v * h3._rate(year, ccy, h3._fx_lookup())


def client_args(w, s):
    """基準市場での評価(顧客向け)。"""
    return dict(artist=w.artist, medium=w.medium, size_cm=w.size, house=s.house, place=s.place,
                creation_year=w.creation_year, edition=w.edition, sell_cost=s.sell_cost,
                buy_cost=s.buy_cost, r=s.r, rho=s.rho)


def price_curve(model, w, s, fair):
    """顧客の提示価格(USD)ごとの元本確保確率・年率リターン中央値。"""
    a = client_args(w, s)
    rows = []
    for p in fair * np.linspace(0.2, 2.0, 37):
        t = h3.value_work(model, **a, horizon_y=s.horizon, buy_price=p)["table"].iloc[-1]
        rows.append({"price": p, "prob": t["P_beat_cost"], "irr": t["IRR_median"]})
    return pd.DataFrame(rows)


def client_view(model, w, s):
    a = client_args(w, s)
    gen = h3.value_work(model, **a, horizon_y=s.horizon)
    fair = gen["fair_now_median"]
    return dict(gen=gen, fair=fair, p_rec=mp.price_at(model, a, s.horizon, s.target_prob),
                p_be=mp.price_at(model, a, s.horizon, 0.5), curve=price_curve(model, w, s, fair))


def premium_ratio(model, house, hammer_usd):
    """仕入れ先ハウス・ハンマー価格での買い手手数料込みの倍率 RP/HP(データからの推定)。"""
    if not model.get("calib"):
        return 1.25
    return calibrate.sell_cost(model["calib"], h3._norm_house(pd.Series([house]))[0], hammer_usd, 0.0)[1]


def acq_cost(model, b, s, hammer_usd):
    """ハンマー価格(または仕入れ価格) -> 取得原価(USD)。"""
    if b.kind == "オークション":
        return hammer_usd * premium_ratio(model, b.source, hammer_usd) * (1 + s.expense)
    return hammer_usd * (1 + s.expense)


def max_hammer(model, b, s, cost_cap):
    """取得原価が cost_cap になるハンマー価格(二分法。手数料率が価格帯で変わるため)。"""
    lo, hi = np.log(cost_cap) - 3, np.log(cost_cap) + 1
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if acq_cost(model, b, s, np.exp(mid)) < cost_cap else (lo, mid)
    return float(np.exp((lo + hi) / 2))


def backtest_note(artist):
    p = os.path.join(paths.run_dir(), paths.SUB["backtest"], "artists.csv")
    if not os.path.exists(p):
        return "バックテスト結果なし"
    t = pd.read_csv(p, index_col=0)
    if artist not in t.index or pd.isna(t.loc[artist, "cov90"]):
        return "バックテスト未検証(データが少ない)"
    return f"バックテストの 90% 範囲の的中率 {t.loc[artist, 'cov90']:.0%}(答え合わせ {int(t.loc[artist, 'n_test']):,} 件)"


def evaluate_buy(model, b, s):
    w = b.work
    year = int(str(b.date)[:4]) if b.date and str(b.date)[:4].isdigit() else model["end_q"].year
    cv = client_view(model, w, s)
    src = None
    if b.kind == "オークション":
        src = h3.value_work(model, artist=w.artist, medium=w.medium, size_cm=w.size, house=b.source or s.house,
                            place=b.place, creation_year=w.creation_year, edition=w.edition, horizon_y=1)
    lo, hi, price = (to_usd(v, b.ccy, s, year) for v in (b.est_lo, b.est_hi, b.price))
    rev = lambda p: p * (1 + s.buy_cost)                         # 顧客の支払額 = 自社の売上
    cap_rec = rev(cv["p_rec"]) * (1 - s.margin)                  # 目標粗利を確保できる取得原価の上限
    cap_be = rev(cv["p_be"]) * (1 - s.margin)
    if b.kind == "オークション":
        h_rec, h_be = max_hammer(model, b, s, cap_rec), max_hammer(model, b, s, cap_be)
        ref_lo, ref_hi = lo, hi
    else:
        h_rec, h_be = cap_rec / (1 + s.expense), cap_be / (1 + s.expense)
        ref_lo = ref_hi = price
    if ref_hi is None and ref_lo is None:
        vd, reason = "参考", "価格情報が無いため、上限だけをお示しする。"
    elif (ref_hi or ref_lo) <= h_rec:
        vd, reason = "推奨", ("エスティメート上限" if b.kind == "オークション" else "提示額") + \
            "で仕入れても、推奨基準の提示価格で目標粗利を確保できる。"
    elif (ref_lo or ref_hi) <= h_be:
        vd, reason = "条件付き", f"上限 {mp.yen(h_rec, s)} までなら推奨。それを超えると、提示価格を損益分岐側に寄せる必要がある。"
    else:
        vd, reason = "見送り", "エスティメート下限でも、損益分岐の提示価格で目標粗利を確保できない。" \
            if b.kind == "オークション" else "提示額では、損益分岐の提示価格でも目標粗利を確保できない。"
    sims = []
    for label, h in [("エスティメート下限", lo), ("エスティメート上限", hi), ("仕入れ価格", price), ("入札上限(推奨)", h_rec)]:
        if h is None or (label.startswith("入札") and b.kind != "オークション"):
            continue
        c = acq_cost(model, b, s, h)
        row = {"label": label, "hammer": h, "cost": c}
        for k, p in [("rec", cv["p_rec"]), ("be", cv["p_be"])]:
            row[f"gp_{k}"] = rev(p) - c; row[f"gm_{k}"] = 1 - c / rev(p)
        sims.append(row)
    return dict(cv=cv, src=src, lo=lo, hi=hi, price=price, h_rec=h_rec, h_be=h_be, vd=vd, reason=reason,
                sims=sims, year=year)


# ---------------- 図 ----------------
def plot_price_curve(cv, s, path, cost=None, figsize=(8.6, 2.6)):
    t = cv["curve"]; k = s.fx / 1e4
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(k * t["price"], t["prob"], color=C_SERIES, lw=2, label=f"顧客の元本確保確率(保有 {s.horizon} 年)")
    ax.axhline(s.target_prob, color=C_MUTED, lw=0.8, ls=":")
    for p, lab in [(cv["p_rec"], "上限目安"), (cv["p_be"], "損益分岐")]:
        ax.axvline(k * p, color=C_TEXT2, lw=0.8, ls="--")
        ax.text(k * p, 0.98, f" {lab}", fontsize=7.5, color=C_TEXT2, va="top")
    ax.axvline(k * cv["fair"], color=C_SERIES, lw=0.8, ls=":")
    ax.text(k * cv["fair"], 0.04, " 市場価格", fontsize=7.5, color=C_SERIES)
    if cost:
        ax2 = ax.twinx()
        gm = 1 - cost / (t["price"] * (1 + s.buy_cost))
        ax2.plot(k * t["price"], gm, color=C_BE, lw=1.4, label="自社の粗利率(右軸)")
        ax2.set_ylim(-0.5, 1); ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax2.spines["right"].set_visible(True); ax2.tick_params(labelsize=7)
        ax2.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.12))
    ax.set_xlim(0, k * t["price"].max()); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("顧客への提示価格(万円、手数料抜き)", fontsize=8); ax.tick_params(labelsize=7)
    ax.grid(color=C_GRID, lw=0.8); ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ---------------- PDF 共通 ----------------
W, H = A4
M = 14 * mm
CW = W - 2 * M


def table(rows, widths, size=7.6):
    tb = Table([[para(str(v), size, MUTED if i == 0 else INK) for v in r] for i, r in enumerate(rows)], colWidths=widths)
    tb.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
                            ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
                            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return tb


def header(c, title, s, right2):
    c.setFont(FONT, 16); c.setFillColor(INK); c.drawString(M, H - M - 6 * mm, title)
    c.setFont(FONT, 8); c.setFillColor(MUTED)
    c.drawRightString(W - M, H - M - 2 * mm, f"{datetime.date.today():%Y年%m月%d日}  /  {s.company}  /  社外秘")
    c.drawRightString(W - M, H - M - 6 * mm, right2)
    c.setStrokeColor(INK); c.setLineWidth(0.8); c.line(M, H - M - 9 * mm, W - M, H - M - 9 * mm)
    return H - M - 13 * mm


def work_block(c, w, y, extra_rows):
    """画像(無ければ枠)と作品情報。描いた後の下端 y を返す。"""
    IMG = 44 * mm
    if w.image:
        ir = ImageReader(w.image); iw, ih = ir.getSize()
        k = min(IMG / iw, IMG / ih); dw, dh = iw * k, ih * k
        c.drawImage(ir, M + (IMG - dw) / 2, y - IMG + (IMG - dh) / 2, dw, dh, mask="auto")
    else:
        c.setFillColor(FILL); c.setStrokeColor(RULE); c.setDash(3, 2); c.rect(M, y - IMG, IMG, IMG, fill=1)
        c.setDash(); c.setFillColor(MUTED); c.setFont(FONT, 9); c.drawCentredString(M + IMG / 2, y - IMG / 2, "作品画像")
    x2 = M + IMG + 6 * mm; w2 = CW - IMG - 6 * mm
    size_txt = f"{w.height_cm:g} × {w.width_cm:g} cm" if w.height_cm and w.width_cm else f"最大辺 {w.size:g} cm"
    rows = [("作品 ID / 作家", f"{w.id} / {w.artist}"), ("タイトル", w.title or "Untitled"),
            ("種別 / サイズ", f"{w.medium} / {size_txt}"),
            ("制作年 / 版", (f"{w.creation_year:g}" if w.creation_year else "不明") + " / " +
             (f"{w.edition:g}" if w.edition else "一点物"))] + extra_rows
    yy = draw(c, kv_table(rows, [30 * mm, w2 - 30 * mm], size=8), x2, y, w2)
    return min(y - IMG, yy) - 4 * mm


def verdict_band(c, y, vd, text):
    BH = 11 * mm
    c.setFillColor(colors.HexColor(VERDICT_COLOR[vd])); c.roundRect(M, y - BH, 28 * mm, BH, 2 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont(FONT, 13); c.drawCentredString(M + 14 * mm, y - BH / 2 - 2 * mm, vd)
    c.setFillColor(FILL); c.roundRect(M + 30 * mm, y - BH, CW - 30 * mm, BH, 2 * mm, fill=1, stroke=0)
    p = para(text, 8.3, leading=12); _, ph = p.wrapOn(c, CW - 34 * mm, BH)
    p.drawOn(c, M + 33 * mm, y - BH / 2 - ph / 2)
    return y - BH - 4 * mm


def footer(c, s, model):
    c.setStrokeColor(RULE); c.setLineWidth(0.4); c.line(M, 11 * mm, W - M, 11 * mm)
    c.setFont(FONT, 6.5); c.setFillColor(MUTED)
    c.drawString(M, 7.5 * mm, f"社内資料(取得原価・粗利を含むため顧客に渡さない)。モデル: {os.path.basename(paths.run_dir())}"
                 f" / 予測起点 {model['end_q']} / 1 USD = {s.fx:g} 円。統計的な推定であり、結果を保証するものではない。")


def notes_block(c, y, model, w, s, cv):
    d = model["drift"].loc[w.artist]
    g0 = cv["gen"]["table"].iloc[0]
    items = [f"・{w.artist} の価格指数の成長率は年 {d['growth_shrunk_y']:+.1%}(作家単独 {d['growth_raw_y']:+.1%} を市場平均へ寄せた値)、"
             f"落札データ {int(model['hed']['n_by_artist'][w.artist]):,} 件。{backtest_note(w.artist)}。",
             f"・同じ属性でも価格の 90% 範囲は約 {g0.p95 / g0.p5:.0f} 倍。状態・来歴・出来は評価に含まれない(実査で上下させる)。",
             f"・市場価格は {s.house}・{s.place} でのオークション落札価格(買い手手数料込み)相当。顧客の手取り = 市場価格 x "
             f"(1 - {s.sell_cost:.0%})、支払額 = 提示価格 x (1 + {s.buy_cost:.0%})。"] + [f"・注意: {t}" for t in w.warn]
    return draw(c, para("<br/>".join(items), 7.3, leading=10.5), M, y, CW)


# ---------------- 社内: 仕入れ判断 ----------------
def pdf_buy(model, b, s, ev, chart, path):
    w, cv = b.work, ev["cv"]
    c = canvas.Canvas(path, pagesize=A4); c.setTitle(f"仕入れ判断 {w.id} {w.artist}"); c.setAuthor(s.company)
    y = header(c, "仕入れ判断シート(社内用)", s, f"{b.kind} / {b.source or '-'} {b.place if b.kind == 'オークション' else ''}"
               f"  {b.date or ''}")
    est = (f"{b.ccy} {b.est_lo:,.0f} 〜 {b.est_hi:,.0f}(ハンマー)= {mp.yen(ev['lo'], s)} 〜 {mp.yen(ev['hi'], s)}"
           if b.est_lo and b.est_hi else "-")
    extra = [("エスティメート", est)] if b.kind == "オークション" else \
        [("仕入れ価格", f"{b.ccy} {b.price:,.0f} = {mp.yen(ev['price'], s)}" if b.price else "-")]
    y = work_block(c, w, y, extra)

    rows = [["項目", "金額", "説明"]]
    if ev["src"] is not None:
        g = ev["src"]["table"].iloc[0]
        rows.append(["仕入れ先での落札予想", f"{mp.yen(ev['src']['fair_now_median'], s)}",
                     f"{b.source}・{b.place} での手数料込み落札価格の中央値(90% 範囲 {mp.yen(g.p5, s)} 〜 {mp.yen(g.p95, s)})"])
    g0 = cv["gen"]["table"].iloc[0]
    rows += [["市場価格(基準市場)", mp.yen(cv["fair"], s), f"{s.house}・{s.place} 相当の中央値(90% 範囲 {mp.yen(g0.p5, s)} 〜 {mp.yen(g0.p95, s)})"],
             ["顧客提示価格の上限目安", mp.yen(cv["p_rec"], s), f"顧客の元本確保確率 {s.target_prob:.0%}(保有 {s.horizon} 年)"],
             ["顧客提示価格の損益分岐", mp.yen(cv["p_be"], s), "同 50%"],
             ["入札上限(推奨)" if b.kind == "オークション" else "仕入れ価格の上限(推奨)", f"<b>{mp.yen(ev['h_rec'], s)}</b>",
              f"上限目安で販売して粗利率 {s.margin:.0%} を確保できる" + ("ハンマー価格" if b.kind == "オークション" else "価格")],
             ["入札上限(最大)" if b.kind == "オークション" else "仕入れ価格の上限(最大)", mp.yen(ev["h_be"], s),
              f"損益分岐の提示価格で粗利率 {s.margin:.0%}"]]
    y = draw(c, table(rows, [40 * mm, 28 * mm, CW - 68 * mm]), M, y, CW) - 4 * mm
    y = verdict_band(c, y, ev["vd"], ev["reason"])

    if ev["sims"]:
        rows = [["仕入れ値の想定", "ハンマー / 仕入れ価格", "取得原価", "粗利(上限目安で販売)", "粗利率", "粗利(損益分岐で販売)", "粗利率"]]
        for r in ev["sims"]:
            rows.append([r["label"], mp.yen(r["hammer"], s), mp.yen(r["cost"], s), mp.yen(r["gp_rec"], s) if r["gp_rec"] > 0
                         else f"-{mp.yen(-r['gp_rec'], s)}", f"{r['gm_rec']:.0%}",
                         mp.yen(r["gp_be"], s) if r["gp_be"] > 0 else f"-{mp.yen(-r['gp_be'], s)}", f"{r['gm_be']:.0%}"])
        y = draw(c, para("粗利のシミュレーション", 9.5), M, y, CW)
        y = draw(c, table(rows, [CW * f for f in (0.18, 0.15, 0.13, 0.17, 0.08, 0.19, 0.10)]), M, y - 1 * mm, CW)
        y = draw(c, para(f"取得原価 = ハンマー x 買い手手数料の倍率(データからの推定)x (1 + 諸経費率 {s.expense:.0%})。"
                         "粗利 = 顧客の支払額(提示価格 + 購入手数料)- 取得原価。売却時の手数料収入は含まない。", 6.8, MUTED),
                 M, y - 0.5 * mm, CW) - 3 * mm
    y = draw(c, para("顧客への提示価格と元本確保確率", 9.5), M, y, CW)
    ir = ImageReader(chart); iw, ih = ir.getSize(); ch = CW * ih / iw
    c.drawImage(ir, M, y - ch - 1 * mm, CW, ch); y -= ch + 3 * mm
    notes_block(c, y, model, w, s, cv)
    footer(c, s, model); c.showPage(); c.save()


# ---------------- 社内: 価格設定の補助 ----------------
def pdf_price(model, st, s, cv, chart, path):
    w = st.work
    c = canvas.Canvas(path, pagesize=A4); c.setTitle(f"価格設定 {w.id} {w.artist}"); c.setAuthor(s.company)
    y = header(c, "提示価格の設定資料(社内用)", s, f"在庫 {w.id}" + (f"  取得日 {st.date}" if st.date else ""))
    extra = [("取得原価", mp.yen(st.cost, s) if st.cost else "未入力(粗利は出さない)")]
    y = work_block(c, w, y, extra)
    g0 = cv["gen"]["table"].iloc[0]
    summ = [["項目", "金額", "説明"],
            ["市場価格(基準市場)", f"<b>{mp.yen(cv['fair'], s)}</b>", f"{s.house}・{s.place} 相当の中央値(90% 範囲 {mp.yen(g0.p5, s)} 〜 {mp.yen(g0.p95, s)})"],
            ["提示価格の上限目安", f"<b>{mp.yen(cv['p_rec'], s)}</b>", f"顧客の元本確保確率 {s.target_prob:.0%}(保有 {s.horizon} 年)"],
            ["提示価格の損益分岐", mp.yen(cv["p_be"], s), "同 50%。これを超えると元本割れの方が起きやすい"]]
    y = draw(c, table(summ, [40 * mm, 28 * mm, CW - 68 * mm]), M, y, CW) - 4 * mm

    # 候補価格の表: 市場価格の倍率 + 上限目安・損益分岐
    a = client_args(w, s)
    cands = sorted({round(cv["fair"] * m, -3) for m in (0.6, 0.8, 1.0, 1.2, 1.5)} | {cv["p_rec"], cv["p_be"]})
    rows = [["提示価格", "市場価格比", "顧客の支払額", f"元本確保確率({s.horizon} 年)", "年率リターン中央値"] +
            (["自社の粗利", "粗利率"] if st.cost else [])]
    for p in cands:
        t = h3.value_work(model, **a, horizon_y=s.horizon, buy_price=p)["table"].iloc[-1]
        mark = " (上限目安)" if p == cv["p_rec"] else " (損益分岐)" if p == cv["p_be"] else ""
        r = [mp.yen(p, s) + mark, f"{p / cv['fair']:.2f} 倍", mp.yen(p * (1 + s.buy_cost), s),
             f"{t['P_beat_cost']:.0%}", f"{t['IRR_median']:+.1%}"]
        if st.cost:
            gp = p * (1 + s.buy_cost) - st.cost
            r += [mp.yen(gp, s) if gp > 0 else f"-{mp.yen(-gp, s)}", f"{gp / (p * (1 + s.buy_cost)):.0%}"]
        rows.append(r)
    n = len(rows[0])
    y = draw(c, para("提示価格の候補", 9.5), M, y, CW)
    y = draw(c, table(rows, [CW / n] * n), M, y - 1 * mm, CW) - 4 * mm
    y = draw(c, para("顧客への提示価格と元本確保確率" + ("・自社の粗利率" if st.cost else ""), 9.5), M, y, CW)
    ir = ImageReader(chart); iw, ih = ir.getSize(); ch = CW * ih / iw
    c.drawImage(ir, M, y - ch - 1 * mm, CW, ch); y -= ch + 3 * mm
    notes_block(c, y, model, w, s, cv)
    footer(c, s, model); c.showPage(); c.save()


# ---------------- 顧客向け提案書(提示価格がある在庫) ----------------
def client_proposal(model, st, s, out_dir):
    w = st.work
    a = SimpleNamespace(row=st.row, client=st.client, artist=w.artist, title=w.title, medium=w.medium, size_cm=w.size,
                        height_cm=w.height_cm, width_cm=w.width_cm, house=s.house, place=s.place,
                        creation_year=w.creation_year, edition=w.edition, buy_price=st.price, image=w.image,
                        warn=[], fx=s.fx, buy_cost=s.buy_cost, sell_cost=s.sell_cost, target_prob=s.target_prob,
                        horizon=s.horizon, r=s.r, rho=s.rho, advisor=s.company)
    ev = mp.evaluate(model, a)
    os.makedirs(out_dir, exist_ok=True)
    mp.save_table(ev, a, os.path.join(out_dir, "tv_table.csv"))
    tmp = os.path.join(out_dir, ".chart_pdf.png")
    mp.plot_chart(ev, tmp, a, figsize=(8.6, 2.25))
    mp.build_pdf(ev, a, tmp, os.path.join(out_dir, "proposal.pdf"))
    os.remove(tmp)
    return ev


# ---------------- main ----------------
def safe(t):
    return re.sub(r"[^\w\-]+", "_", t)


def main():
    ap = argparse.ArgumentParser(description="入力ブックから社内資料と顧客向け提案書を作る")
    ap.add_argument("--init", action="store_true", help="入力ブックを作る(既にあれば作らない)")
    ap.add_argument("--book", default=BOOK)
    arg = ap.parse_args()
    model = mp.load_model()
    os.makedirs(IMAGES, exist_ok=True)
    if arg.init:
        if os.path.exists(arg.book):
            raise SystemExit(f"{arg.book} は既にある(上書きしない)。")
        init_book(model, arg.book)
        print(f"[init] {arg.book} を作った。画像は {IMAGES}/ に置く。")
        return

    s, works, buys, stocks, errors = read_book(model, arg.book)
    for e in errors:
        print(f"[error] {e}")
    D_BUY, D_PRICE, D_CLIENT = paths.out("internal_buy"), paths.out("internal_price"), paths.out("proposals")
    summary, tmp = [], os.path.join(paths.run_dir(), ".chart.png")

    for b in buys:
        ev = evaluate_buy(model, b, s)
        plot_price_curve(ev["cv"], s, tmp)
        out = os.path.join(D_BUY, safe(f"{b.work.id}_{b.work.artist}_{b.source}") + ".pdf")
        pdf_buy(model, b, s, ev, tmp, out)
        for t in b.work.warn + b.warn:
            print(f"[warn]  仕入れ候補 {b.row} 行目: {t}")
        print(f"[仕入れ] {b.work.id} {b.work.artist} @ {b.source}: {ev['vd']}  入札上限 {mp.yen(ev['h_rec'], s)}  -> {out}")
        summary.append({"資料": "仕入れ判断", "作品ID": b.work.id, "作家": b.work.artist, "タイトル": b.work.title,
                        "仕入れ先": b.source, "判定": ev["vd"], "市場価格(円)": round(ev["cv"]["fair"] * s.fx),
                        "提示価格の上限目安(円)": round(ev["cv"]["p_rec"] * s.fx),
                        "入札上限・推奨(円)": round(ev["h_rec"] * s.fx), "出力": out})

    for st in stocks:
        cv = client_view(model, st.work, s)
        plot_price_curve(cv, s, tmp, cost=st.cost)
        out = os.path.join(D_PRICE, safe(f"{st.work.id}_{st.work.artist}") + ".pdf")
        pdf_price(model, st, s, cv, tmp, out)
        print(f"[価格設定] {st.work.id} {st.work.artist}: 上限目安 {mp.yen(cv['p_rec'], s)} / 損益分岐 {mp.yen(cv['p_be'], s)}  -> {out}")
        row = {"資料": "価格設定", "作品ID": st.work.id, "作家": st.work.artist, "タイトル": st.work.title,
               "市場価格(円)": round(cv["fair"] * s.fx), "提示価格の上限目安(円)": round(cv["p_rec"] * s.fx),
               "損益分岐(円)": round(cv["p_be"] * s.fx), "出力": out}
        summary.append(row)
        if st.price and st.client:
            d = os.path.join(D_CLIENT, safe(f"{st.work.id}_{st.client}"))
            ev = client_proposal(model, st, s, d)
            print(f"[顧客提案] {st.work.id} {st.client} 様: {ev['verdict']}  -> {d}/proposal.pdf")
            summary.append({"資料": "顧客提案", "作品ID": st.work.id, "作家": st.work.artist, "タイトル": st.work.title,
                            "顧客名": st.client, "提示価格(円)": round(st.price * s.fx), "判定": ev["verdict"],
                            "出力": f"{d}/proposal.pdf"})
        elif st.price or st.client:
            print(f"[warn]  在庫 {st.row} 行目: 顧客向け提案書には顧客名と提示価格の両方が必要")
    if os.path.exists(tmp):
        os.remove(tmp)
    if summary:
        p = os.path.join(paths.run_dir(), "資料一覧.csv")
        pd.DataFrame(summary).to_csv(p, index=False, encoding="utf-8-sig")
        print(f"[out]   {len(summary)} 件。一覧: {p}")
    if errors:
        raise SystemExit(f"{len(errors)} 件の入力エラー(上の [error] を参照)")


if __name__ == "__main__":
    main()
