# -*- coding: utf-8 -*-
"""
入力シート(Excel)から、作品ごとの TV 表・グラフと顧客向け購入提案書(A4 1 枚)を作る
==================================================================================
    python3 code/proposal/make_proposal.py --init   # data/proposal_input/input.xlsx(入力シート)を作る。既にあれば作らない
    python3 code/proposal/make_proposal.py          # input.xlsx の「作品」シートの各行について提案書を作る

入力はすべて data/proposal_input/input.xlsx で行う(Python を触る必要はない)。
    「作品」シート: 1 行 = 1 作品。作家・種別・ハウス・開催地はプルダウンから選ぶ(モデルにある名前の一覧)。
                   「作成」列に ○ を付けた行だけ作る(全行空欄なら全行)。
    「設定」シート: 為替レート・手数料・推奨基準・保有年数・持続率 rho・提案者名。
    画像: data/proposal_input/images/ にファイルを置き、「画像ファイル」列にファイル名を書く。空欄なら枠だけ出る
          (後から画像を置いて再実行すれば差し込まれる)。

立場: 顧客の購入から売却までを仲介する。顧客の負担は
    取得コスト = 提示価格 x (1 + 購入手数料)
    売却手取り = 売却時の市場価格 x (1 - 売却手数料)
市場価格はオークション落札価格(買い手手数料込み)相当とみなし、hedonic_3 の TV 分布(USD)を使う。
金額は「設定」シートの為替レートで円にして表示する(入力の提示価格も円)。

使うモデル: results/ の最新フォルダの model.pkl(提案書もそのフォルダの proposals/ に出る = どのモデルで作ったか分かる)

出力: results/<日時>/proposals/<日付>_<作家>_<タイトル or サイズ>/
    tv_table.csv   保有年数ごとの市場価格の分布・手取り・元本確保確率・年率リターンの分位点(円)
    tv_chart.png   市場価格の見通しのグラフ
    proposal.pdf   顧客向け購入提案書 A4 1 枚
    results/<日時>/proposals/summary.csv  今回作った全作品の判定一覧

元本確保確率: 保有 h 年後の売却手取りが取得コストを上回る確率(要求収益率 0 のとき)。
推奨購入上限: 元本確保確率が「推奨基準」になる提示価格。損益分岐価格: 同 50%(= 年率リターン中央値 0)。
どちらも購入価格による条件付け(持続率 rho)込みで二分法で解く。
判定: 提示価格 <= 推奨購入上限 なら「推奨」、<= 損益分岐価格 なら「条件付き」、それ以外は「見送り」。
"""
import os, sys, re, pickle, argparse, datetime
from types import SimpleNamespace
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                     # noqa: E402
import h3                                        # noqa: E402

INPUT = os.path.join(paths.PROPOSAL_IN, "input.xlsx")
IMAGES = os.path.join(paths.PROPOSAL_IN, "images")

# ---------------- 入力シートの定義 ----------------
S_WORKS, S_SETTINGS, S_LISTS = "作品", "設定", "選択肢"
WORK_COLS = [  # (見出し, 説明, 列幅)
    ("作成", "○ を付けた行だけ作る(全行空欄なら全行)", 6),
    ("顧客名", "提案書のヘッダーに『様』付きで表示", 12),
    ("作家", "プルダウンから選ぶ", 20),
    ("タイトル", "", 28),
    ("種別", "プルダウンから選ぶ", 14),
    ("縦 cm", "", 8),
    ("横 cm", "", 8),
    ("制作年", "不明なら空欄", 8),
    ("エディション数", "一点物・不明なら空欄", 10),
    ("想定売却ハウス", "プルダウン(一覧に無いハウスは Other 扱い)", 20),
    ("開催地", "プルダウン(一覧に無い国は Other 扱い)", 12),
    ("提示価格(円)", "手数料抜き。空欄なら推奨購入上限だけ出す", 14),
    ("画像ファイル", "data/proposal_input/images/ に置いたファイル名。空欄なら枠だけ", 22),
    ("持続率ρ(個別)", "空欄なら設定シートの値", 10),
]
SETTINGS = [  # (項目, 既定値, 説明)
    ("為替レート(円/USD)", 150, "金額の円換算に使う一律のレート"),
    ("購入手数料", 0.09, "提示価格に対する率"),
    ("売却手数料", 0.09, "売却時の市場価格に対する率"),
    ("推奨基準(元本確保確率)", 0.6, "推奨購入上限 = この確率で元本を確保できる価格"),
    ("保有年数", 5, "年"),
    ("要求収益率(年)", 0.0, "0 なら『元本確保』の確率。例 0.03 = 年 3% を上回る確率"),
    ("持続率ρ", None, "空欄ならリピートセールからの推定値。安く買えた差のうち売却時まで残る割合"),
    ("提案者名", "Art_Pricing", "提案書のヘッダーに表示"),
]

# ---------------- 見た目 ----------------
C_SERIES, C_MUTED, C_GRID, C_TEXT2 = "#2a78d6", "#a3a29c", "#e6e5e0", "#52514e"
C_BE = "#c0443a"
plt.rcParams.update({"font.family": ["Hiragino Sans", "DejaVu Sans"], "axes.edgecolor": C_GRID,
                     "axes.labelcolor": C_TEXT2, "xtick.color": C_TEXT2, "ytick.color": C_TEXT2,
                     "axes.spines.top": False, "axes.spines.right": False})
pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
FONT = "HeiseiKakuGo-W5"
INK, MUTED, RULE, FILL = (colors.HexColor(c) for c in ("#1f1e1c", "#6b6a66", "#d9d8d2", "#f3f2ee"))
VERDICT_COLOR = {"推奨": "#1f8a5b", "条件付き": "#c98a1b", "見送り": "#c0443a", "参考": "#6b6a66"}
GLYPH = str.maketrans({"–": "-", "−": "-", "~": "～"})   # HeiseiKakuGo に無い字形


def style(size, color=INK, leading=None):
    return ParagraphStyle(f"s{size}", fontName=FONT, fontSize=size, leading=leading or size * 1.5,
                          textColor=color, wordWrap="CJK")


def para(t, size=8.5, color=INK, leading=None):
    return Paragraph(t.translate(GLYPH), style(size, color, leading))


def yen(usd_v, a):
    """USD の値を円で読みやすく(1 億円以上は億円、それ未満は万円)。"""
    v = usd_v * a.fx
    return f"{v/1e8:,.2f}億円" if v >= 1e8 else f"{v/1e4:,.0f}万円"


def man(usd_v, a):
    return f"{usd_v * a.fx / 1e4:,.0f}"


# ---------------- 入力シート ----------------
def model_choices(model):
    lv = model["hed"]["design"].levels
    return {"作家": sorted(model["hed"]["artists"]), "種別": lv["medium"],
            "ハウス": lv["house"], "開催地": lv["place"]}


def init_template(model, path=INPUT):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter as L

    head = Font(bold=True); note = Font(color="6B6A66", size=9)
    fill = PatternFill("solid", fgColor="F3F2EE")
    wb = Workbook()
    ws = wb.active; ws.title = S_WORKS
    for j, (h, d, w) in enumerate(WORK_COLS, 1):
        ws.cell(1, j, h).font = head; ws.cell(1, j).fill = fill
        c = ws.cell(2, j, d); c.font = note; c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[L(j)].width = w
    ws.row_dimensions[2].height = 42
    ws.freeze_panes = "A3"
    # 記入例(画像は空欄)
    ex = ["○", "", "Yayoi Kusama", "記入例(この行は消して使う)", "Painting", 100, 100, 2019, None,
          "Phillips", "UK", 64_000_000, "", None]
    for j, v in enumerate(ex, 1):
        ws.cell(3, j, v)

    ch = model_choices(model)
    wl = wb.create_sheet(S_LISTS)
    col_of = {}
    for j, (k, vals) in enumerate(ch.items(), 1):
        wl.cell(1, j, k).font = head
        for i, v in enumerate(vals, 2):
            wl.cell(i, j, v)
        wl.column_dimensions[L(j)].width = 24
        col_of[k] = f"'{S_LISTS}'!${L(j)}$2:${L(j)}${len(vals) + 1}"
    for name, key, strict in [("作家", "作家", True), ("種別", "種別", True),
                              ("想定売却ハウス", "ハウス", False), ("開催地", "開催地", False)]:
        j = [h for h, _, _ in WORK_COLS].index(name) + 1
        dv = DataValidation(type="list", formula1=col_of[key], allow_blank=True,
                            errorStyle="stop" if strict else "warning",
                            error=("一覧から選んでください" if strict else
                                   "一覧に無い名前はモデル上 Other として評価されます"))
        ws.add_data_validation(dv); dv.add(f"{L(j)}3:{L(j)}500")

    st = wb.create_sheet(S_SETTINGS, 1)
    for j, (h, w) in enumerate([("項目", 26), ("値", 12), ("説明", 60)], 1):
        st.cell(1, j, h).font = head; st.cell(1, j).fill = fill
        st.column_dimensions[L(j)].width = w
    for i, (k, v, d) in enumerate(SETTINGS, 2):
        st.cell(i, 1, k); st.cell(i, 2, v); st.cell(i, 3, d).font = note
    wb.save(path)


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return None
    return float(str(v).replace(",", "").replace("円", "").replace("¥", ""))


def read_input(model, path=INPUT):
    if not os.path.exists(path):
        raise SystemExit(f"{path} が無い。先に python3 code/proposal/make_proposal.py --init で作る。")
    st = pd.read_excel(path, sheet_name=S_SETTINGS, header=0)
    cfg = {k: v for k, v in zip(st["項目"], st["値"])}
    get = lambda k, d: d if pd.isna(cfg.get(k, np.nan)) else cfg[k]
    base = dict(fx=float(get("為替レート(円/USD)", 150)), buy_cost=float(get("購入手数料", 0.09)),
                sell_cost=float(get("売却手数料", 0.09)), target_prob=float(get("推奨基準(元本確保確率)", 0.6)),
                horizon=int(get("保有年数", 5)), r=float(get("要求収益率(年)", 0.0)),
                rho=_num(cfg.get("持続率ρ")), advisor=str(get("提案者名", "Art_Pricing")))

    df = pd.read_excel(path, sheet_name=S_WORKS, header=0, skiprows=[1], dtype=object)
    df = df[df["作家"].notna()]
    if df["作成"].notna().any():
        df = df[df["作成"].astype(str).str.strip().isin(["○", "〇", "o", "O", "1", "TRUE", "True"])]
    ch = model_choices(model)
    arts = {x.lower(): x for x in ch["作家"]}
    rows, errors = [], []
    for i, r in df.iterrows():
        n = i + 3                                               # Excel の行番号(見出し + 説明行)
        msg = lambda t: errors.append(f"作品シート {n} 行目: {t}")
        artist = arts.get(str(r["作家"]).strip().lower())
        if not artist:
            msg(f"モデルに無い作家『{r['作家']}』"); continue
        medium = str(r["種別"]).strip() if pd.notna(r["種別"]) else "Painting"
        if medium not in ch["種別"]:
            msg(f"種別『{medium}』は一覧に無い"); continue
        h_cm, w_cm = _num(r["縦 cm"]), _num(r["横 cm"])
        if not (h_cm or w_cm):
            msg("縦・横のどちらかが必要"); continue
        house = str(r["想定売却ハウス"]).strip() if pd.notna(r["想定売却ハウス"]) else "Christie's"
        place = str(r["開催地"]).strip() if pd.notna(r["開催地"]) else "USA"
        warn = []
        if h3._norm_house(pd.Series([house]))[0] not in ch["ハウス"]:
            warn.append(f"ハウス『{house}』は一覧に無いので Other 扱い")
        if place not in ch["開催地"]:
            warn.append(f"開催地『{place}』は一覧に無いので Other 扱い")
        img = str(r["画像ファイル"]).strip() if pd.notna(r["画像ファイル"]) else ""
        img_path = os.path.join(IMAGES, img) if img else None
        if img_path and not os.path.exists(img_path):
            warn.append(f"画像 {img} が data/proposal_input/images/ に無いので枠だけ出す"); img_path = None
        price_yen = _num(r["提示価格(円)"])
        a = SimpleNamespace(**base)
        a.__dict__.update(
            row=n, client=str(r["顧客名"]).strip() if pd.notna(r["顧客名"]) else None,
            artist=artist, title=str(r["タイトル"]).strip() if pd.notna(r["タイトル"]) else None,
            medium=medium, size_cm=None, height_cm=h_cm, width_cm=w_cm, house=house, place=place,
            creation_year=_num(r["制作年"]), edition=_num(r["エディション数"]),
            buy_price=price_yen / base["fx"] if price_yen else None, image=img_path, warn=warn)
        if _num(r["持続率ρ(個別)"]) is not None:
            a.rho = _num(r["持続率ρ(個別)"])
        rows.append(a)
    return rows, errors


# ---------------- 評価 ----------------
def load_model(path=None):
    path = path or paths.model_path()
    if not os.path.exists(path):
        raise SystemExit(f"{path} が無い。先に python3 run_all.py を実行。")
    with open(path, "rb") as f:
        return pickle.load(f)


def price_at(model, w, horizon, target):
    """保有 horizon 年の元本確保確率が target になる提示価格(USD, 二分法)。価格が高いほど確率は単調に下がる(rho < 1)。"""
    fair = h3.value_work(model, **w, horizon_y=horizon)["fair_now_median"]
    lo, hi = np.log(fair) - 6, np.log(fair) + 6
    for _ in range(60):
        mid = (lo + hi) / 2
        p = h3.value_work(model, **w, horizon_y=horizon, buy_price=np.exp(mid))["table"].iloc[-1]["P_beat_cost"]
        lo, hi = (mid, hi) if p > target else (lo, mid)
    return float(np.exp((lo + hi) / 2))


def verdict(buy, limit, breakeven, horizon, target):
    if buy is None:
        return "参考", "提示価格が未定のため、推奨購入上限と損益分岐価格をお示しします。"
    if buy <= limit:
        return "推奨", (f"提示価格は推奨購入上限の {buy/limit:.0%} です。保有 {horizon} 年で元本を確保できる確率が "
                       f"{target:.0%} 以上見込めます。")
    if buy <= breakeven:
        return "条件付き", (f"提示価格は損益分岐価格の内側({buy/breakeven:.0%})ですが、推奨購入上限を "
                         f"{buy/limit-1:.0%} 上回ります。価格交渉の余地をご検討ください。")
    return "見送り", (f"提示価格は損益分岐価格を {buy/breakeven-1:.0%} 上回ります。保有 {horizon} 年後の手取りが"
                     "取得コストを下回る可能性が高い水準です。")


def evaluate(model, a):
    size = a.size_cm or max(v for v in (a.height_cm, a.width_cm) if v)
    w = dict(artist=a.artist, medium=a.medium, size_cm=size, house=a.house, place=a.place,
             creation_year=a.creation_year, edition=a.edition,
             sell_cost=a.sell_cost, buy_cost=a.buy_cost, r=a.r, rho=a.rho)
    gen = h3.value_work(model, **w, horizon_y=a.horizon)
    res = h3.value_work(model, **w, horizon_y=a.horizon, buy_price=a.buy_price) if a.buy_price else gen
    limit = price_at(model, w, a.horizon, a.target_prob)
    breakeven = price_at(model, w, a.horizon, 0.5)
    vd, reason = verdict(a.buy_price, limit, breakeven, a.horizon, a.target_prob)
    lvl = model["trends"][a.artist]["disp"]["as"][:, 0]
    recent = float(np.exp(lvl[-1] - lvl[-9]) - 1) if len(lvl) > 8 else np.nan   # 直近 2 年の指数変化
    q_end = model["end_q"].quarter
    return dict(artist=a.artist, size=size, w=w, gen=gen, res=res, limit=limit, breakeven=breakeven,
                verdict=vd, reason=reason, recent=recent, n_lots=int(model["hed"]["n_by_artist"][a.artist]),
                end_q=model["end_q"], season=float(np.exp(model.get("seasonal", np.zeros(4))[q_end - 1]) - 1),
                market=float(np.exp(4 * model["market"]["drift_market_q"]) - 1))


# ---------------- 出力: 表・グラフ ----------------
def save_table(ev, a, path):
    t = ev["res"]["table"].copy()
    t.insert(0, "holding_years", t.pop("year"))
    t["net_proceeds_median"] = (1 - ev["res"]["params"]["sell_cost"]) * t["median"]
    money = ["mean", "median", "p5", "p25", "p75", "p95", "net_mean_disc", "net_proceeds_median"]
    t[money] = t[money] * a.fx
    t.rename(columns={c: f"{c}_jpy" for c in money}).to_csv(path, index=False)


def plot_chart(ev, path, a, figsize=(8, 4.2), title=None):
    t = ev["res"]["table"]; k = a.fx / 1e4                      # 万円
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(t["year"], k * t["p5"], k * t["p95"], color=C_SERIES, alpha=0.12, lw=0, label="5–95%")
    ax.fill_between(t["year"], k * t["p25"], k * t["p75"], color=C_SERIES, alpha=0.25, lw=0, label="25–75%")
    ax.plot(t["year"], k * t["median"], color=C_SERIES, lw=2, label="中央値")
    if a.buy_price:
        be = a.buy_price * (1 + a.buy_cost) / (1 - a.sell_cost)   # 手取りが取得コストに並ぶ市場価格
        ax.axhline(k * a.buy_price, color=C_TEXT2, lw=1, ls=":")
        ax.text(t["year"].iloc[-1], k * a.buy_price, "提示価格 ", fontsize=8, color=C_TEXT2, va="top", ha="right")
        ax.axhline(k * be, color=C_BE, lw=1.2, ls="--", label="元本確保に必要な売却価格")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xticks(t["year"])
    ax.set_xlabel("保有年数"); ax.set_ylabel("市場価格(万円)")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    ax.grid(color=C_GRID, lw=0.8); ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=4)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


# ---------------- 出力: 提案書 PDF ----------------
def draw(c, flow, x, y_top, width):
    """flowable を (x, y_top) から下へ描き、描いた後の下端 y を返す。"""
    _, h = flow.wrapOn(c, width, 1000)
    flow.drawOn(c, x, y_top - h)
    return y_top - h


def kv_table(rows, widths, size=8.3):
    t = Table([[para(k, size, MUTED), para(v, size)] for k, v in rows], colWidths=widths)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return t


def tv_table(ev, a, width):
    t = ev["res"]["table"]; sc = ev["res"]["params"]["sell_cost"]
    head = ["保有年数", "市場価格<br/>中央値", "市場価格<br/>5%", "市場価格<br/>95%", "手取り<br/>中央値"]
    if a.buy_price:
        head += ["元本確保<br/>確率", "年率リターン<br/>5%", "年率リターン<br/>中央値", "年率リターン<br/>95%"]
    rows = [head]
    pct = lambda v: "-" if pd.isna(v) else f"{v:+.1%}"
    for _, r in t.iterrows():
        row = [f"{int(r.year)} 年", man(r["median"], a), man(r.p5, a), man(r.p95, a), man((1 - sc) * r["median"], a)]
        if a.buy_price:
            row += ["-" if pd.isna(r.get("P_beat_cost")) else f"{r.P_beat_cost:.0%}",
                    pct(r.get("IRR_p5")), pct(r.get("IRR_median")), pct(r.get("IRR_p95"))]
        rows.append(row)
    n = len(head)
    tb = Table([[para(v, 7.6, MUTED if i == 0 else INK) for v in r] for i, r in enumerate(rows)],
               colWidths=[width / n] * n)
    tb.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE),
                            ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                            ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return tb


def build_pdf(ev, a, chart_path, path):
    W, H = A4
    M = 14 * mm
    CW = W - 2 * M
    c = canvas.Canvas(path, pagesize=A4)
    title_txt = a.title or "Untitled"
    c.setTitle(f"作品購入のご提案 {ev['artist']} {title_txt}"); c.setAuthor(a.advisor)
    prm = ev["res"]["params"]

    # ヘッダー
    c.setFont(FONT, 17); c.setFillColor(INK)
    c.drawString(M, H - M - 6 * mm, "作品購入のご提案")
    c.setFont(FONT, 8); c.setFillColor(MUTED)
    c.drawRightString(W - M, H - M - 2 * mm, f"{datetime.date.today():%Y年%m月%d日}  /  {a.advisor}")
    if a.client:
        c.drawRightString(W - M, H - M - 6 * mm, f"{a.client} 様")
    c.setStrokeColor(INK); c.setLineWidth(0.8)
    c.line(M, H - M - 9 * mm, W - M, H - M - 9 * mm)
    y = H - M - 13 * mm

    # 画像(無ければ後から差し込む枠) + 作品情報
    IMG = 58 * mm
    if a.image:
        ir = ImageReader(a.image); iw, ih = ir.getSize()
        s = min(IMG / iw, IMG / ih); dw, dh = iw * s, ih * s
        c.drawImage(ir, M + (IMG - dw) / 2, y - IMG + (IMG - dh) / 2, dw, dh, mask="auto")
    else:
        c.setFillColor(FILL); c.setStrokeColor(RULE); c.setDash(3, 2); c.rect(M, y - IMG, IMG, IMG, fill=1)
        c.setDash(); c.setFillColor(MUTED); c.setFont(FONT, 9)
        c.drawCentredString(M + IMG / 2, y - IMG / 2, "作品画像")
    x2 = M + IMG + 6 * mm; w2 = CW - IMG - 6 * mm
    size_txt = (f"{a.height_cm:g} × {a.width_cm:g} cm" if a.height_cm and a.width_cm else f"最大辺 {ev['size']:g} cm")
    info = [("作家", ev["artist"]), ("タイトル", title_txt),
            ("種別 / サイズ", f"{a.medium} / {size_txt}"),
            ("制作年 / 版", (f"{a.creation_year:g}" if a.creation_year else "不明") + " / " +
             (f"{a.edition:g}" if a.edition else "一点物"))]
    yy = draw(c, para("作品情報", 10), x2, y, w2)
    yy = draw(c, kv_table(info, [30 * mm, w2 - 30 * mm]), x2, yy - 1 * mm, w2)
    g0 = ev["gen"]["table"].iloc[0]
    summ = [("市場価格の目安", f"<b>{yen(ev['gen']['fair_now_median'], a)}</b>(90% の範囲 {yen(g0.p5, a)} 〜 {yen(g0.p95, a)})")]
    if a.buy_price:
        summ += [("提示価格", f"<b>{yen(a.buy_price, a)}</b>(市場価格の目安の {a.buy_price/ev['gen']['fair_now_median']:.2f} 倍)"),
                 ("取得コスト", f"{yen(a.buy_price * (1 + a.buy_cost), a)}(購入手数料 {a.buy_cost:.0%} 込み)")]
    summ += [("推奨購入上限", f"<b>{yen(ev['limit'], a)}</b>(保有 {a.horizon} 年で元本確保確率 {a.target_prob:.0%})"),
             ("損益分岐価格", f"{yen(ev['breakeven'], a)}(同 50%)")]
    yy = draw(c, para("評価サマリー", 10), x2, yy - 3 * mm, w2)
    yy = draw(c, kv_table(summ, [30 * mm, w2 - 30 * mm]), x2, yy - 1 * mm, w2)
    y = min(y - IMG, yy) - 5 * mm

    # 判定バンド
    BH = 13 * mm
    c.setFillColor(colors.HexColor(VERDICT_COLOR[ev["verdict"]]))
    c.roundRect(M, y - BH, 30 * mm, BH, 2 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont(FONT, 14)
    c.drawCentredString(M + 15 * mm, y - BH / 2 - 2.2 * mm, ev["verdict"])
    c.setFillColor(FILL); c.roundRect(M + 32 * mm, y - BH, CW - 32 * mm, BH, 2 * mm, fill=1, stroke=0)
    r_last = ev["res"]["table"].iloc[-1]
    line2 = (f"保有 {a.horizon} 年: 元本確保確率 {r_last.P_beat_cost:.0%} / 年率リターン 中央値 {r_last.IRR_median:+.1%}"
             f"(90% の範囲 {r_last.IRR_p5:+.1%} 〜 {r_last.IRR_p95:+.1%})" if a.buy_price else
             f"保有 {a.horizon} 年後の市場価格: 中央値 {yen(r_last['median'], a)}(90% の範囲 {yen(r_last.p5, a)} 〜 {yen(r_last.p95, a)})")
    p = para(f"{ev['reason']}<br/>{line2}", 8.5, leading=13)
    _, ph = p.wrapOn(c, CW - 36 * mm, BH)
    p.drawOn(c, M + 35 * mm, y - BH / 2 - ph / 2)
    y -= BH + 4 * mm

    # グラフ
    ir = ImageReader(chart_path); iw, ih = ir.getSize()
    ch = CW * ih / iw
    y = draw(c, para(f"市場価格の見通し — 保有 {a.horizon} 年まで", 10), M, y, CW)
    c.drawImage(ir, M, y - ch - 1 * mm, CW, ch)
    y -= ch + 3 * mm

    # 表
    y = draw(c, tv_table(ev, a, CW), M, y, CW)
    y = draw(c, para(f"単位 万円(1 USD = {a.fx:g} 円で換算)。手取り = 市場価格 × (1 − 売却手数料 {prm['sell_cost']:.0%})。"
                     "元本確保確率 = 手取りが取得コストを上回る確率。年率リターンは手数料控除後の取得コストに対する年率。",
                     7, MUTED), M, y - 1 * mm, CW)
    y -= 3 * mm

    # 根拠・条件・リスク(2 列)
    d = ev["res"]["drift"]
    xb = np.exp(ev["res"]["x_beta"])
    round_trip = 1 - (1 - prm["sell_cost"]) / (1 + prm["buy_cost"])
    rho_src = "同一作品の再販データから推定" if a.rho is None else "担当者の設定値"
    left = ["<b>評価の根拠</b>",
            f"・{ev['artist']} の品質調整済み価格指数の成長率は年 {d['growth_shrunk_y']:+.1%} と見込んでいます"
            f"(落札データ {ev['n_lots']:,} 件、作家単独の推定 {d['growth_raw_y']:+.1%} を市場平均 {ev['market']:+.1%} へ寄せた値)。",
            f"・本作の属性(種別・サイズ・制作年・想定市場)は、同作家の基準作品(版画・中央サイズ)の約 {xb:,.1f} 倍の価格水準です。",
            "<b>取引条件と前提</b>",
            f"・手数料は購入時 {prm['buy_cost']:.0%}・売却時 {prm['sell_cost']:.0%} です。往復で取得コストの約 {round_trip:.0%} に"
            "相当し、これを価格上昇で回収する必要があります。",
            (f"・市場価格より安く(高く)購入できた差は、その {prm['rho']:.0%} が売却時まで残ると見込んでいます({rho_src})。"
             if prm["rho"] > 0 else "・売却時の市場価格は、ご購入価格に関係なく作品の属性(作家・種別・サイズ・制作年など)から推定しています。")]
    right = ["<b>リスク</b>",
             f"・直近 2 年の作家の価格指数は {ev['recent']:+.0%} です(季節調整済み)。" if np.isfinite(ev["recent"]) else "",
             f"・同じ属性の作品でも価格のばらつきが大きく、90% の範囲で約 {g0.p95/g0.p5:.0f} 倍の幅があります。",
             "・作品の状態・真贋・来歴・展覧会歴は評価に含まれていません。実物の確認で上下します。",
             f"・売却時期は {ev['end_q'].quarter} 四半期(季節効果 {ev['season']:+.0%})を想定しています。夏季(7〜9 月)は"
             "1〜2 割低くなる傾向があります。"]
    colw = (CW - 6 * mm) / 2
    yl = draw(c, para("<br/>".join(t for t in left if t), 7.5, leading=10.8), M, y, colw)
    yr = draw(c, para("<br/>".join(t for t in right if t), 7.5, leading=10.8), M + colw + 6 * mm, y, colw)

    # フッター
    c.setStrokeColor(RULE); c.setLineWidth(0.4); c.line(M, 11 * mm, W - M, 11 * mm)
    c.setFont(FONT, 6.5); c.setFillColor(MUTED)
    c.drawString(M, 7.5 * mm, "本資料はオークション落札データに基づく統計的な推定であり、将来の価格や収益を保証するものではありません。")
    c.showPage(); c.save()
    return min(yl, yr)


# ---------------- main ----------------
def make_one(model, a):
    ev = evaluate(model, a)
    name = a.title or f"{ev['size']:g}cm"
    out = os.path.join(paths.out("proposals"), re.sub(r"[^\w\-]+", "_", f"{datetime.date.today():%Y%m%d}_{ev['artist']}_{name}"))
    os.makedirs(out, exist_ok=True)
    save_table(ev, a, os.path.join(out, "tv_table.csv"))
    plot_chart(ev, os.path.join(out, "tv_chart.png"), a,
               title=f"{ev['artist']} / {a.title or ''} {a.medium} {ev['size']:g}cm  市場価格の見通し(万円)")
    pdf_chart = os.path.join(out, ".chart_pdf.png")
    plot_chart(ev, pdf_chart, a, figsize=(8.6, 2.25))
    bottom = build_pdf(ev, a, pdf_chart, os.path.join(out, "proposal.pdf"))
    os.remove(pdf_chart)
    if bottom < 12 * mm:
        a.warn.append("本文がフッターに重なっている可能性がある")
    return ev, out


def main():
    ap = argparse.ArgumentParser(description="入力シート(data/proposal_input/input.xlsx)から顧客向け購入提案書を作る")
    ap.add_argument("--init", action="store_true", help="入力シート data/proposal_input/input.xlsx を作る(既にあれば作らない)")
    ap.add_argument("--input", default=INPUT)
    a = ap.parse_args()
    model = load_model()
    os.makedirs(IMAGES, exist_ok=True)
    if a.init:
        if os.path.exists(a.input):
            raise SystemExit(f"{a.input} は既にある(上書きしない)。作り直すなら先に移動か削除を。")
        init_template(model, a.input)
        print(f"[init] {a.input} を作った。「作品」「設定」シートに入力し、画像は {IMAGES}/ に置く。")
        return

    rows, errors = read_input(model, a.input)
    for e in errors:
        print(f"[error] {e}")
    summary = []
    for w in rows:
        ev, out = make_one(model, w)
        for t in w.warn:
            print(f"[warn]  {w.row} 行目: {t}")
        print(f"[ok]    {w.row} 行目 {ev['artist']} / {w.title or ''}: {ev['verdict']}  -> {out}/proposal.pdf")
        summary.append({"行": w.row, "顧客名": w.client, "作家": ev["artist"], "タイトル": w.title,
                        "判定": ev["verdict"], "市場価格の目安(円)": round(ev["gen"]["fair_now_median"] * w.fx),
                        "提示価格(円)": round(w.buy_price * w.fx) if w.buy_price else None,
                        "推奨購入上限(円)": round(ev["limit"] * w.fx), "損益分岐価格(円)": round(ev["breakeven"] * w.fx),
                        "元本確保確率": ev["res"]["table"].iloc[-1].get("P_beat_cost"),
                        "画像": "あり" if w.image else "なし", "出力": out})
    if summary:
        P = paths.out("proposals")
        pd.DataFrame(summary).to_csv(os.path.join(P, "summary.csv"), index=False, encoding="utf-8-sig")
        print(f"[out]   {len(summary)} 件。一覧: {os.path.join(P, 'summary.csv')}")
    if errors:
        raise SystemExit(f"{len(errors)} 行は入力エラーで作っていない(上の [error] を参照)")


if __name__ == "__main__":
    main()
