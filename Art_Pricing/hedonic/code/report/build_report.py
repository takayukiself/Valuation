# -*- coding: utf-8 -*-
"""
Art_Pricing のモデル解説 PDF を作る(hedonic_3 モデル)
=================================
    python3 run_all.py                # 通常はこちら(推定・検証の後にこの PDF まで作る)
    python3 hedonic/code/report/build_report.py    # 単独: hedonic/results/ の最新フォルダの結果から作り直す
    -> results/<日時>/report/Art_Pricing_モデル解説_<日時>.pdf

社員向けの構成: 第 1 部 全体像(数式なし) / 第 2 部 結果の見方 / 第 3 部 どこまで信用できるか / 付録(数式・データ・コード・設定)。
章番号は build() の CH で決める。表・数値は結果フォルダの CSV と model.pkl から読み、考察の多くは結果から自動で書く。
データを見て書いた定性的な記述(3 章のピークの時期など)は手で更新すること。
"""
import os, sys, re, json, inspect, tempfile, datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, KeepTogether)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                    # noqa: E402
import h3, fit, predict, event_study, backtest  # noqa: E402

TODAY = datetime.date.today().isoformat()
TITLE = "Art_Pricing 作品価格モデル 解説"

# ---------------- スタイル ----------------
pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
FONT = "HeiseiKakuGo-W5"
INK, MUTED, RULE, ACCENT, FILL = (colors.HexColor(c) for c in ("#1f1e1c", "#6b6a66", "#d9d8d2", "#2a78d6", "#f3f2ee"))
S = {
    "title": ParagraphStyle("title", fontName=FONT, wordWrap="CJK", fontSize=20, leading=28, textColor=INK, spaceAfter=4),
    "sub":   ParagraphStyle("sub", fontName=FONT, wordWrap="CJK", fontSize=11, leading=16, textColor=MUTED, spaceAfter=2),
    "h1":    ParagraphStyle("h1", fontName=FONT, wordWrap="CJK", keepWithNext=1, fontSize=14.5, leading=21, textColor=INK, spaceBefore=10, spaceAfter=6),
    "h2":    ParagraphStyle("h2", fontName=FONT, wordWrap="CJK", keepWithNext=1, fontSize=11.5, leading=17, textColor=INK, spaceBefore=8, spaceAfter=4),
    "body":  ParagraphStyle("body", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK, spaceAfter=4),
    "bul":   ParagraphStyle("bul", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK, leftIndent=12,
                            bulletIndent=2, spaceAfter=3),
    "eq":    ParagraphStyle("eq", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK, leftIndent=14,
                            backColor=FILL, borderPadding=(5, 6, 5, 6), spaceBefore=4, spaceAfter=8),
    "cap":   ParagraphStyle("cap", fontName=FONT, wordWrap="CJK", fontSize=8.2, leading=12, textColor=MUTED, spaceAfter=8),
    "cell":  ParagraphStyle("cell", fontName=FONT, wordWrap="CJK", fontSize=8.2, leading=11.5, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName=FONT, wordWrap="CJK", fontSize=8.2, leading=11.5, textColor=MUTED),
    "warn":  ParagraphStyle("warn", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK,
                            backColor=colors.HexColor("#fbe9e7"), borderPadding=(6, 7, 6, 7), spaceBefore=4, spaceAfter=10),
    "box":   ParagraphStyle("box", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK, leftIndent=12,
                            bulletIndent=2, spaceAfter=3),
}
W = A4[0] - 36 * mm
H_MAX = 205 * mm


# HeiseiKakuGo に無い字形を置き換える(en dash・マイナス記号は空白に、~ は上付きの波線になる)
GLYPH = str.maketrans({"–": "-", "−": "-", "~": "～",
                       # アクセント付きの欧文字は字間が空くのでアクセントを外す(Lévy -> Levy, König -> Konig)
                       "é": "e", "è": "e", "ê": "e", "á": "a", "à": "a", "ä": "a", "ö": "o", "ó": "o",
                       "ü": "u", "ú": "u", "í": "i", "ñ": "n", "ç": "c", "É": "E", "Ö": "O", "Ü": "U"})


def P(t, st="body"):
    return Paragraph(t.translate(GLYPH), S[st])


def bullets(items, st="bul"):
    return [Paragraph(t.translate(GLYPH), S[st], bulletText="•") for t in items]


def table(rows, widths, header=True, align_right=()):
    data = [[c if not isinstance(c, str) else Paragraph(c.translate(GLYPH), S["cellh" if (header and i == 0) else "cell"])
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK if header else RULE),
          ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for c in align_right:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def figure(path, caption, width=1.0):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    w = W * width
    h = min(w * ih / iw, H_MAX)                # 縦長の図は 1 ページに収まるよう縮める
    return KeepTogether([Image(path, width=h * iw / ih, height=h), P(caption, "cap")])


def discussion(items, title="考察"):
    return KeepTogether([P(title, "h2")] + bullets(items, "box"))


def pct(x, d=1, sign=True):
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def line_of(obj):
    return inspect.getsourcelines(obj)[1]


def on_page(c, doc):
    c.saveState()
    c.setFont(FONT, 7.5); c.setFillColor(MUTED)
    c.drawString(18 * mm, A4[1] - 11 * mm, TITLE)
    c.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))
    c.setStrokeColor(RULE); c.setLineWidth(0.4)
    c.line(18 * mm, A4[1] - 12.5 * mm, A4[0] - 18 * mm, A4[1] - 12.5 * mm)
    c.restoreState()


# ---------------- 図(このレポート用に追加で作るもの) ----------------
def plot_seasonal(m, path):
    e, se = np.asarray(m["seasonal"]), np.asarray(m["seasonal_se"])
    fig, ax = plt.subplots(figsize=(7, 2.8))
    x = np.arange(4)
    ax.bar(x, np.exp(e) - 1, color=fit.C_SERIES, width=0.55)
    ax.errorbar(x, np.exp(e) - 1, yerr=[np.exp(e) - np.exp(e - 1.96 * se), np.exp(e + 1.96 * se) - np.exp(e)],
                fmt="none", ecolor=fit.C_TEXT2, elinewidth=1.2, capsize=3)
    for i, v in enumerate(np.exp(e) - 1):
        ax.text(i, v + (0.012 if v >= 0 else -0.012), f"{v:+.1%}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9, color=fit.C_TEXT2)
    ax.axhline(0, color=fit.C_MUTED, lw=1)
    ax.set_xticks(x); ax.set_xticklabels(["Q1(1–3月)", "Q2(4–6月)", "Q3(7–9月)", "Q4(10–12月)"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(min(np.exp(e) - 1) - 0.07, max(np.exp(e) - 1) + 0.07)
    ax.set_title("四半期の季節効果(全作家共通、年平均 = 0)と 95% 区間", loc="left", fontsize=10)
    ax.grid(axis="y", color=fit.C_GRID, lw=0.8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


FX_REPORT = 150                                   # 円の併記に使う一律のレート(円/USD)


def yen(usd):
    v = usd * FX_REPORT
    return f"{v/1e8:,.2f} 億円" if v >= 1e8 else f"{v/1e4:,.0f} 万円"


def usd_yen(usd):
    return f"${usd:,.0f}({yen(usd)})"


def part(A, title, sub):
    A(PageBreak())
    A(Spacer(1, 60))
    A(P(title, "title"))
    A(P(sub, "sub"))
    A(PageBreak())


def warn(A, text):
    A(P(text, "warn"))


# ---------------- 第 2 部: 類似作品・作品群・ギャラリー ----------------
def comparables_section(A, m, n):
    C = paths.out("comparables")
    A(P(f"{n}. 類似作品のトレンド", "h1"))
    p = os.path.join(C, "comparables.csv")
    A(P("作家全体の相場(3 章)と、特定の種類の作品の相場は違うことがある。そこで、入力した作品に近い作品の売買履歴だけを取り出し、"
        "その動きを見る。見たい作品は input/類似作品_入力.xlsx に、作家・種別・サイズ・制作年をプルダウンで選んで入れる。"))
    A(KeepTogether(bullets([
        "<b>図の見方</b>: 灰色の点 = その作家の全落札、<b>橙</b> = 入力した作品に近い作品の落札と、その平滑線(実線)・予測(破線と帯)、"
        "<b>緑</b> = 比較用の別の条件(入力シートの「比較_」の列)、<b>青</b> = 作家全体のモデルを、類似作品の属性で価格に換算した線。",
        "<b>近い作品の条件</b>: 同じ作家・同じ種別で、サイズ ±30%・制作年 ±5 年(入力シートの「設定」で変えられる)。"
        "件数が足りなければ幅を 1.5 倍・2 倍・3 倍と広げる。サイズ・制作年が不明の落札は使わない。",
        "<b>読み方</b>: 橙が青より速く伸びていれば、その種類の作品は作家全体より強い。ただし類似作品は生の落札価格をそのまま使うので、"
        "時期によって出てくる作品の質が違うと、その影響も伸びに含まれる。帯は『典型的な価格水準』の 90% 区間で、個々の落札はさらにばらつく。",
    ])))
    if not os.path.exists(p) or pd.read_csv(p).empty:
        A(P("入力シートが無いか、図を作れた行が無いため省略。")); A(PageBreak()); return
    t = pd.read_csv(p)
    for k, (_, r) in enumerate(t.iterrows(), 1):
        A(figure(os.path.join(C, r.figure), f"図 {n}-{k} {r.artist} / {r.medium} {r.size_cm:g}cm / {r.creation_year:g} 年制作に近い作品。"
                 f"類似作品 {int(r.n_comps)} 件(サイズ {r.size_range}cm、制作年 {r.year_range} 年)。"))
        gap = r.growth_y - r.model_growth_y
        lv_gap = r.level_now_usd / r.model_level_now_usd - 1
        note = [f"現在の典型的な価格は {usd_yen(r.level_now_usd)}。作家全体のモデルで換算した {usd_yen(r.model_level_now_usd)} より {pct(lv_gap, 0)}。",
                f"類似作品だけで見た伸びは年 {pct(r.growth_y)}(95% 区間 {pct(r.growth_lo, 0)}〜{pct(r.growth_hi, 0)})、作家全体は年 {pct(r.model_growth_y)}。" +
                ("類似作品の方がかなり強い。ただし、昔の類似作品に小品や評価の低い作品が多かっただけ、という可能性もある。"
                 if gap > 0.05 else "類似作品の方がかなり弱い。" if gap < -0.05 else "作家全体とほぼ同じ。"),
                f"{int(r.n_quarters)} 四半期に落札あり({r.first_sale} 〜 {r.last_sale})。"]
        if "cmp_n" in t and pd.notna(r.get("cmp_n")):
            note.append(f"<b>緑(比較: {r.cmp_medium} {r.cmp_size_cm:g}cm・{r.cmp_creation_year:g} 年)</b>: {int(r.cmp_n)} 件、"
                        f"現在の典型的な価格 {usd_yen(r.cmp_level_now_usd)}、伸びは年 {pct(r.cmp_growth_y)}"
                        f"(95% 区間 {pct(r.cmp_growth_lo, 0)}〜{pct(r.cmp_growth_hi, 0)})。"
                        + ("橙の方が速く伸びている。" if r.growth_y - r.cmp_growth_y > 0.03 else
                           "緑の方が速く伸びている。" if r.cmp_growth_y - r.growth_y > 0.03 else "伸びは橙とほぼ同じ。"))
        if r.widened > 1:
            note.append(f"類似作品が少なかったため、条件の幅を {r.widened:g} 倍に広げた。")
        if r.n_comps < 30:
            note.append("件数が 30 未満なので参考程度。")
        A(KeepTogether(bullets(note, "box")))
    A(PageBreak())


def screening_section(A, m, n, n_cmp, n_bt):
    S = paths.out("screening")
    A(P(f"{n}. 上昇トレンドの作品群", "h1"))
    p = os.path.join(S, "screening.csv")
    if not os.path.exists(p):
        A(P("この結果フォルダにスクリーニングの結果が無いため省略(input/作品群スクリーニング_入力.xlsx を作って run_all.py)。"))
        A(PageBreak()); return
    t = pd.read_csv(p); chk = pd.read_csv(os.path.join(S, "screening_check.csv"))
    mj_p = os.path.join(S, "screening_major.csv")
    mj = pd.read_csv(mj_p) if os.path.exists(mj_p) else pd.DataFrame(columns=["artist"])
    import screening as sc
    st = sc.read_book()[0] if os.path.exists(sc.BOOK) else {k: v for k, v, _ in sc.SETTINGS}
    lvl = float(st["悲観シナリオの水準"])
    if len(chk):
        good = ((chk["realized_top3"] > chk["realized_all_median"]) & (chk["spearman"] > 0.2)).all()
        warn(A, "<b>先に読む注意</b>: 5 年前の時点で同じ順位を作って答え合わせすると、" +
             "、".join(f"{c.artist} は上位 3 作品群のその後の伸びが年 {pct(c.realized_top3, 0)}(全作品群の中央値 {pct(c.realized_all_median, 0)})"
                       for _, c in chk.iterrows()) +
             ("で、順位にある程度の予測力があった。" if good else
              "で、<b>上位の作品群がその後よく伸びたわけではなかった</b>。この順位は『過去にどう伸びてきたか』の整理であり、"
              "将来の値上がりを約束するものではない。候補の絞り込みに使い、個別作品は実査と類似作品のグラフで確かめること。"))
    A(P(f"{n_cmp} 章の考え方を作家の作品全体に広げ、伸びている作品の種類を総当たりで探した。対象の作家と条件は "
        "input/作品群スクリーニング_入力.xlsx で変えられる。"))
    A(KeepTogether(bullets([
        f"<b>作品群</b>: 同じ作家で、種別 × サイズ帯({'・'.join(sc.SIZE_LABELS)})× 制作年代(10 年ごと)が同じ落札の集まり。"
        f"落札が {int(st['最低件数'])} 件未満、または直近 3 年の落札が {int(st['直近の最低件数'])} 件未満の作品群は外す(今の流通が少ない)。",
        f"<b>並べ方 = 悲観シナリオの伸び</b>: 予測の伸びから誤差の分を割り引いた値(片側 {lvl:.0%} の下限。{1 - lvl:.0%} の確率でこれを下回る)。"
        "伸びが強く誤差が小さい作品群ほど上位で、伸びがかなり強ければ誤差が大きめでも上位に残る。",
        f"<b>すべて下降の作家</b>: 流通量の多い作品群に上昇と言えるものが無いときは、件数の条件を {int(st['ニッチの最低件数'])} 件・"
        f"直近 {int(st['ニッチの直近の最低件数'])} 件まで下げ、伸びがプラスの作品群を「参考(件数少)」として載せる。",
    ])))
    for k, (artist, g) in enumerate(t.groupby("artist", sort=False), 1):
        main_n = int((~g["niche"]).sum())
        g = g[g["listed"]]
        niche = bool(g["niche"].any())
        rows = [["順位", "作品群", "件数(直近 3 年)", "現在の水準", "予測の伸び(年)", "95% 区間", "悲観シナリオ", "上昇の確率"]]
        for _, r in g.iterrows():
            rows.append([f"{int(r['rank'])}", f"{r.medium} {r.size_band}・{int(r.decade)} 年代" + ("<br/>参考(件数少)" if r.niche else ""),
                         f"{int(r.n)}({int(r.n_recent3y)})", f"${r.level_now_usd:,.0f}<br/>{yen(r.level_now_usd)}",
                         pct(r.growth_y), f"{pct(r.growth_lo95, 0)}〜{pct(r.growth_hi95, 0)}",
                         f"<b>{pct(r.growth_pessimistic)}</b>", f"{r.p_up:.0%}"])
        A(P(f"{n}.{k} {artist}" +
            (f"(流通量の多い {main_n} 作品群に上昇と言えるものは無く、ニッチな作品群から {len(g)} 個を参考として掲載)" if niche
             else f"(作品群 {main_n} 個のうち上位 {len(g)})"), "h2"))
        A(table(rows, [0.06, 0.26, 0.12, 0.14, 0.10, 0.12, 0.11, 0.09], align_right=(2, 3, 4, 6, 7)))
        A(P("現在の水準 = 作品群の典型的な落札価格。上昇の確率 = 予測の伸びが 0 を上回る確率(統計的な目安で、誤差を小さく見積もりがち)。", "cap"))
        f = os.path.join(S, "top_" + re.sub(r"[^\w\-]+", "_", artist) + ".png")
        if os.path.exists(f):
            A(figure(f, f"図 {n}-{k} {artist} の上位 3 作品群" + ("(ニッチ・参考)" if niche else "") +
                     "。紫 = 1 位、赤紫 = 2 位、金 = 3 位。点は各作品群の落札、実線は平滑線、破線と帯は予測と 90% 区間。"))
    items = []
    for artist, g in t.groupby("artist", sort=False):
        if g["niche"].any():
            mg = mj[mj["artist"] == artist]
            big = mg[mg["cut"] == "種別 × サイズ"].sort_values("n", ascending=False).head(4)["group"].tolist()
            n_down = int((mg["growth_y"] < 0).sum())
            nt = g[g["niche"]].iloc[0]
            items.append(f"<b>{artist}</b>: 流通量の多い作品群({'・'.join(big)} などの主力)では、どの切り方(種別 / 種別 × サイズ / "
                         f"種別 × サイズ × 年代)でも下降トレンドで、上昇と言える作品群は無い"
                         f"(落札 {int(st['流通量の多い作品群の件数'])} 件以上の {len(mg)} 作品群のうち {n_down} 個が下降、残りも誤差の範囲)。"
                         f"上昇が見えるのはニッチな作品群だけで、1 位は {nt.medium} {nt.size_band}・{int(nt.decade)} 年代"
                         f"({int(nt.n)} 件、年 {pct(nt.growth_y)}、悲観 {pct(nt.growth_pessimistic)})。件数が少なく、"
                         "新作が二次市場に出た直後の値付けの動きを拾っている可能性もあるので参考にとどめる。")
            continue
        g = g[~g["niche"]]
        top = g.iloc[0]; up = g[g["growth_pessimistic"] > 0]
        items.append(f"<b>{artist}</b>: 1 位は {top.medium} {top.size_band}・{int(top.decade)} 年代(年 {pct(top.growth_y)}、悲観 {pct(top.growth_pessimistic)})。"
                     f"悲観シナリオでもプラスの作品群は {len(up)} / {len(g)} 個。"
                     + (f"上位は {g.head(3)['medium'].mode().iloc[0]} が中心。" if len(g) >= 3 else ""))
    for _, c in chk.iterrows():
        items.append(f"<b>答え合わせ({c.artist})</b>: {c.origin} 時点の順位で見ると、その後の伸び(年)は上位 3 作品群 {pct(c.realized_top3)}、"
                     f"全作品群の中央値 {pct(c.realized_all_median)}、下位 3 {pct(c.realized_bottom3)}。順位と実際の伸びの相関 {c.spearman:+.2f}"
                     f"(作品群 {int(c.n_groups)} 個)。")
    items.append(f"<b>注意</b>: 予測の伸びは直近 15 年の平均で、ブームの後の調整は織り込みにくい({n_bt} 章: 作家ごとの伸びの予測力は弱い)。"
                 "作品群の中でも、出来・状態・来歴で価格は大きく違う。")
    A(discussion(items, "考察(結果から自動生成)"))
    A(PageBreak())


def gallery_section(A, m, n, es):
    G = paths.out("gallery")
    A(P(f"{n}. ギャラリーの格・美術館収蔵と価格", "h1"))
    A(P("「格の高いギャラリーに所属すると価格が上がるか」「美術館に収蔵されると価格が上がるか」を、2 つの方法で確かめた。"
        f"どちらも予測モデル本体には入れていない(理由は {n}.4)。"))
    have = os.path.exists(os.path.join(G, "gallery_effects.csv"))
    t1b = c_b = None; to1 = pd.DataFrame()
    if have:
        eff = pd.read_csv(os.path.join(G, "gallery_effects.csv"))
        tr = pd.read_csv(os.path.join(G, "gallery_transitions.csv"))
        stt = pd.read_csv(os.path.join(G, "gallery_states.csv"))
        tiers = pd.read_csv(os.path.join(paths.REF, "gallery_tiers.csv"))
        arts = sorted(stt["artist"].unique()); excluded = sorted(set(m["trends"]) - set(arts))
        base_n = stt[np.isfinite(stt["alpha"]) & (stt["state"] == "無所属")]
        A(P(f"{n}.1 ギャラリーの格(Tier)ごとの価格水準", "h2"))
        A(KeepTogether(bullets([
            f"<b>データ</b>: 原本 Excel の「Museum Gallery Info」シートの Tier 1({(tiers.tier == 1).sum()} 軒)・Tier 2({(tiers.tier == 2).sum()} 軒)"
            "のリスト(一覧は付録 E)と、各作家の「キャリア分析」シートの所属ギャラリーと所属した年。リストに無いギャラリーは「リスト外」。"
            "シートに書かれた Tier はリストと食い違う行があるため使わず、ギャラリー名をリストと照らし合わせて付け直した。",
            "<b>時期ごとの状態</b>: その年までに所属したギャラリーのうち最も上の Tier。最初の所属記録より前は「無所属」。"
            "所属の終了は記録が無いので続くとみなす。",
            "<b>比べ方</b>: 同じ作家の中で、状態が変わる前と後の品質調整済み価格を比べる(市場全体の動きと季節は除く)。"
            "「仕様 B」では、作家ごとの上り調子(直線トレンド)も除く。伸びている作家ほど大手に移るので、その分を取り除くため。",
        ])))
        for k, f in enumerate(["gallery_index_1.png", "gallery_index_2.png"], 1):
            if os.path.exists(os.path.join(G, f)):
                A(figure(os.path.join(G, f), f"図 {n}-{k} 作家別の品質調整済み価格指数とギャラリー所属の推移。赤線 = 状態が変わった年"
                         "(上の文字は新しい状態とギャラリー名)、背景の色 = その時期の状態。", width=1.0))
        rows = [["比較", "仕様 A: 差(95% 区間)", "p 値", "仕様 B: 差(95% 区間)", "p 値", "変化のある作家"]]
        a_, b_ = eff[eff.spec == "A"].set_index("state"), eff[eff.spec == "B"].set_index("state")
        lab = lambda st_: st_ if "−" in st_ else f"{st_} − 無所属"
        for st_ in a_.index:
            ra, rb = a_.loc[st_], b_.loc[st_] if st_ in b_.index else None
            rows.append([lab(st_), f"{pct(ra.pct, 0)}({pct(ra.lo, 0)}〜{pct(ra.hi, 0)})", f"{ra.p:.2f}",
                         "-" if rb is None else f"{pct(rb.pct, 0)}({pct(rb.lo, 0)}〜{pct(rb.hi, 0)})",
                         "-" if rb is None else f"{rb.p:.2f}",
                         "-" if pd.isna(ra.n_artists_with_change) else f"{int(ra.n_artists_with_change)} 人"])
        A(table(rows, [0.20, 0.24, 0.08, 0.24, 0.08, 0.16]))
        A(P("差 = 同じ作家が左の状態にある時期は、右の状態の時期より品質調整済み価格が何 % 高いか。p 値が 0.05 未満なら偶然とは言いにくい。", "cap"))
        if os.path.exists(os.path.join(G, "gallery_effects.png")):
            A(figure(os.path.join(G, "gallery_effects.png"), f"図 {n}-3 無所属の時期と比べた Tier ごとの価格水準(95% 区間)。", width=0.8))
        A(P(f"{n}.2 移籍の前後の伸び", "h2"))
        rows = [["作家", "年", "変化", "ギャラリー", "前 2 年の伸び(年)", "後 2 年の伸び(年)"]]
        for _, r in tr.iterrows():
            rows.append([r.artist, f"{int(r.year)}", f"{r['from']} → {r['to']}", str(r.gallery)[:28],
                         "-" if pd.isna(r.growth_pre_y) else pct(r.growth_pre_y, 0), "-" if pd.isna(r.growth_post_y) else pct(r.growth_post_y, 0)])
        A(table(rows, [0.20, 0.07, 0.17, 0.26, 0.15, 0.15]))
        A(P("伸び = 平滑化した品質調整済み指数の変化。データの期間内に状態が変わった作家だけ。", "cap"))
        t1a = a_.loc["Tier1"] if "Tier1" in a_.index else None
        t1b = b_.loc["Tier1"] if "Tier1" in b_.index else None
        c_b = b_.loc["Tier1 − リスト外"] if "Tier1 − リスト外" in b_.index else None
        to1 = tr[tr["to"] == "Tier1"]

    A(P(f"{n}.3 所属・収蔵の前後の価格の動き(イベントスタディ)", "h2"))
    A(KeepTogether(bullets([
        f"<b>データ</b>: data/reference/artist_institutions.csv。Tier リストに載るギャラリーへの所属開始年と美術館の収蔵年を、"
        f"AtH Collections・キャリア分析・Web 調査で集めた。オークションデータの期間内の出来事はギャラリー {len(es['g_ev'])} 件・美術館 {len(es['m_ev'])} 件。",
        "<b>比べ方</b>: 出来事の前後 4〜5 年の価格指数を、同じ時期にその出来事が無い作家と比べる。さらに、出来事の前の上り調子を延長した線"
        "から、出来事の後に段差や傾きの変化があるかも見る(トレンド調整版)。",
    ])))
    A(figure(os.path.join(paths.out("event_study"), "4_event_study.png"),
             f"図 {n}-4 単純比較。出来事の 1 年前を 0 とした、対照作家との価格指数の差(log)と 95% 区間。"))
    A(figure(os.path.join(paths.out("event_study"), "5_event_study_detrended.png"),
             f"図 {n}-5 トレンド調整版。出来事の前のトレンドを延長した線からの差。"))
    names = {"gallery": "ギャラリー所属開始", "museum": "美術館収蔵", "museum_exKusama": "美術館収蔵(草間を除く)"}
    rows = [["出来事", "件数", "出来事前の伸び", "段差(p 値)", "傾きの変化/年(p 値)"]]
    for k, r in es["sum"].iterrows():
        rows.append([names.get(k, k), f"{int(r.n_events)}", f"{pct(r.pre_trend_mean,0)}/年",
                     f"{r.jump:+.2f}({r.jump_p:.2f})", f"{r.slope_change:+.3f}({r.slope_change_p:.2f})"])
    A(table(rows, [0.30, 0.10, 0.20, 0.18, 0.22], align_right=(1, 2, 3, 4)))

    # 考察と結論(結果から自動生成)
    sig = lambda p: "偶然とは言いにくい" if p < 0.05 else ("やや偶然とは言いにくい" if p < 0.1 else "偶然の範囲")
    items = []
    if t1b is not None:
        items.append(f"<b>Tier1 の時期</b>: 無所属の時期より {pct(t1a.pct, 0)}(p = {t1a.p:.2f})、上り調子を除くと {pct(t1b.pct, 0)}"
                     f"(p = {t1b.p:.2f}、{sig(t1b.p)})。ただし基準の『無所属』は {len(base_n)} 四半期分しか観測が無く、誤差が大きい。")
    if c_b is not None:
        items.append(f"<b>リスト外 → Tier1</b>(最も多い移籍): 上り調子を除いた差は {pct(c_b.pct, 0)}(95% 区間 {pct(c_b.lo, 0)}〜{pct(c_b.hi, 0)})"
                     "で、Tier1 に移ると価格水準が上がるとは言えない。")
    if len(to1):
        pre, post = to1["growth_pre_y"].median(), to1["growth_post_y"].median()
        items.append(f"<b>移籍のタイミング</b>: Tier1 へ移った {len(to1)} 件の伸びの中央値は、移籍前 2 年が年 {pct(pre, 0)}、後 2 年が年 {pct(post, 0)}。"
                     + ("移籍前の方が伸びが大きい。" if pre - post > 0.05 else "移籍後の方が伸びが大きい。" if post - pre > 0.05
                        else "移籍をきっかけに伸びが加速した形跡は無い。"))
    g_post = es["g"][es["g"].k >= 0].beta.mean(); m_post = es["m"][es["m"].k >= 0].beta.mean()
    items.append(f"<b>ギャラリー所属の前後</b>: 所属の数年前から価格が上がり、所属後は横ばい(単純比較の事後平均 {g_post:+.2f})。"
                 f"上り調子を延長した線と比べると、所属後はむしろ下回る(段差 {es['sum'].loc['gallery','jump']:+.2f})。")
    n_kus = int((es["m_ev"].artist == "Yayoi Kusama").sum())
    items.append(f"<b>美術館収蔵の前後</b>: 単純比較では収蔵後 {pct(np.exp(m_post)-1,0)} だが、収蔵をまたいで同じペースで上がり続けており、"
                 f"上り調子を除くと段差・傾きの変化ともほぼ 0。{len(es['m_ev'])} 件中 {n_kus} 件が草間。")
    items.append("<b>結論</b>: どちらの方法でも、<b>ギャラリーの格・所属・美術館収蔵が価格を押し上げる証拠は無い</b>。"
                 "『上り調子の作家を大手ギャラリーが獲得し、美術館が収蔵する』(価格上昇の結果)と読むのが自然。"
                 "ただし作家 19 人・出来事十数件では精度が足りないので、作家・記録を増やして同じ分析を繰り返す。")
    items.append(f"<b>{n}.4 予測モデルに入れない理由</b>: 上の通り効果が確認できないこと。加えて、Tier は作家 × 時期の情報なので、"
                 "作品ごとの回帰(作家 × 四半期の水準を別に持つ)には直接入れられず、指数の段階で扱う必要がある。")
    if have:
        items.append(f"<b>記録の注意</b>: キャリア分析シートの記録が始まる年より前を無所属とみなすので、記録の漏れがあると誤る(例: Katz の 2002 年以前)。"
                     f"所属の記録が無い作家は対象外({', '.join(excluded) if excluded else 'なし'})。")
    A(discussion(items, "考察と結論(結果から自動生成)"))
    A(PageBreak())


# ---------------- 第 3 部: バックテスト ----------------
def backtest_section(A, n):
    BT = paths.out("backtest")
    path = os.path.join(BT, "lots.csv")
    A(P(f"{n}. 予測精度の検証(バックテスト)", "h1"))
    if not os.path.exists(path):
        A(P("この結果フォルダにバックテストの結果(backtest/lots.csv)が無いため省略。")); A(PageBreak()); return
    cfg = json.load(open(backtest.CONFIG, encoding="utf-8"))
    lots = pd.read_csv(path)
    h3.MIN_LOTS = int(cfg["min_lots"])
    t = backtest.artist_ranking(lots, h3.load_panel(verbose=False))
    tot = backtest.summarize(lots)
    H = cfg["horizon_years"]
    A(P(f"{n}.1 方法", "h2"))
    A(P(f"過去のある時点({'・'.join(cfg['origins'])} の末)までのデータ<b>だけ</b>でモデルを作り直し、その後 1〜{H} 年に実際に売れた作品 "
        f"{int(tot['n']):,} 件の価格を予測して答え合わせした。「当時このモデルを使っていたらどうだったか」の再現。"
        f"対象はその時点で落札 {cfg['min_lots']} 件以上の作家。"))
    A(P(f"{n}.2 全体の結果", "h2"))
    rows = [["項目", "結果", "合格の目安", "判定"]]
    for k, v, g, ok in backtest.judge(tot, cfg["criteria"]):
        rows.append([k, v, g, "合格" if ok else "不合格"])
    A(table(rows, [0.34, 0.26, 0.24, 0.16]))
    A(KeepTogether(bullets([
        "<b>90% 範囲の的中率</b>: 実際の価格が予測の 90% 範囲に入った割合。90% に近いほど、範囲の幅が正しい。",
        "<b>予測の偏り</b>: マイナスは予測が高すぎたこと。5 年先ほど高めに出る傾向がある。",
        f"<b>素朴な予測との比較</b>: 「作家の直近 2 年の中央値」(作品の属性を見ない。誤差 {tot['mae_naive']:.2f})にはモデル(誤差 {tot['mae']:.2f})が"
        f"大きく勝つ = 属性による価格づけは役に立つ。「成長なし」(属性は使うが値動きは 0。誤差 {tot['mae_flat']:.2f})とは同点 = "
        "<b>作家ごとの伸びの予測は当たっていない</b>。",
    ], "box")))
    fig_path = os.path.join(BT, "backtest.png")
    if os.path.exists(fig_path):
        A(figure(fig_path, f"図 {n}-1 バックテストの結果。①範囲の的中率、②予測の偏り、③誤差(素朴な予測との比較)、④元本確保確率の当たり具合。"))
    A(PageBreak())
    A(P(f"{n}.3 作家別: データ数・データの年数・的中率の順位", "h2"))
    A(P(f"順位: データ数 = 落札件数の多い順、年数 = 最初から最新の落札までの期間の長い順、的中率 = 90% 範囲の的中率が "
        f"{backtest.COV_TARGET:.0%} に近い順。偏りは実際の価格が予測より何 % 高かったか(マイナスは予測が高すぎた)。「–」は未検証。"))
    r_ = lambda x: "–" if pd.isna(x) else f"{int(x)}"
    rows = [["作家", "データ数の順位", "年数の順位", "的中率の順位", "落札件数", "年数(最初の年)", "答え合わせ", "90% 的中率", "偏り"]]
    for a, x in t.iterrows():
        rows.append([a, r_(x.rank_lots), r_(x.rank_years), r_(x.rank_cov), f"{int(x.lots):,}",
                     f"{x.years:.1f} 年({x['first'].year})", "–" if pd.isna(x.n_test) else f"{int(x.n_test):,}",
                     "–" if pd.isna(x.cov90) else f"{x.cov90:.1%}", "–" if pd.isna(x.bias) else pct(x.bias, 0)])
    A(table(rows, [0.22, 0.08, 0.08, 0.08, 0.09, 0.14, 0.11, 0.11, 0.09], align_right=(1, 2, 3, 4, 6, 7, 8)))
    A(Spacer(1, 6))
    A(discussion(backtest.artist_findings(t, cfg["criteria"], cfg["min_lots"]), "考察(結果から自動生成)"))
    A(PageBreak())


# ---------------- 本文 ----------------
def build():
    m = predict.load_model()
    OUT, FIG, ES = paths.out("tables"), paths.out("figures"), paths.out("event_study")
    run_name = os.path.basename(paths.run_dir())
    common = pd.read_csv(os.path.join(OUT, "beta_common.csv"), index_col=0)
    summ = pd.read_csv(os.path.join(OUT, "artist_summary.csv"), index_col=0)
    seas = pd.read_csv(os.path.join(OUT, "seasonal.csv"), index_col=0)
    es = {"sum": pd.read_csv(os.path.join(ES, "event_study_detrended_summary.csv"), index_col=0),
          "g": pd.read_csv(os.path.join(ES, "event_study_gallery.csv")), "m": pd.read_csv(os.path.join(ES, "event_study_museum.csv")),
          "g_ev": pd.read_csv(os.path.join(ES, "event_study_gallery_events.csv")),
          "m_ev": pd.read_csv(os.path.join(ES, "event_study_museum_events.csv"))}
    hed = m["hed"]
    n_lots, n_art = int(hed["n_by_artist"].sum()), len(hed["artists"])
    end_q = m["end_q"]
    mk_q, tau_q = m["market"]["drift_market_q"], m["market"]["tau_drift_q"]
    mk_y = np.exp(4 * mk_q) - 1
    se_ = np.asarray(m["seasonal"]); q_end = end_q.quarter; s_end = se_[q_end - 1]
    drift_tab = m["drift"]
    calib = m.get("calib") or {}
    rho = calib.get("rho") or h3.EPS_PERSIST
    c = common

    tmp = tempfile.mkdtemp()
    f_seas = os.path.join(tmp, "seasonal.png"); plot_seasonal(m, f_seas)

    # 6 章の例: 市場価格(中央値)で買い、手数料 9%・9%、割引なし
    ex = dict(artist="Yayoi Kusama", medium="Painting", size_cm=100, house="Christie's", place="Hong Kong", creation_year=1995)
    BUY_FEE, SELL_FEE = 0.09, 0.09
    res_g = h3.value_work(m, **ex, horizon_y=5)
    fair = res_g["fair_now_median"]
    res_b = h3.value_work(m, **ex, horizon_y=5, buy_price=fair, buy_cost=BUY_FEE, sell_cost=SELL_FEE, r=0.0)
    f_tv = os.path.join(tmp, "tv.png")
    predict.plot_tv(res_g, "Yayoi Kusama / Painting 100cm / 1995 / Christie's Hong Kong  将来の落札価格の分布(USD)", f_tv)

    # 結果の要点(1 章で使う)
    bt_tot = None
    if os.path.exists(os.path.join(paths.out("backtest"), "lots.csv")):
        bt_tot = backtest.summarize(pd.read_csv(os.path.join(paths.out("backtest"), "lots.csv")))
    cmp_p = os.path.join(paths.out("comparables"), "comparables.csv")
    cmp_t = pd.read_csv(cmp_p) if os.path.exists(cmp_p) else pd.DataFrame()
    g0 = res_g["table"].iloc[0]

    story = []
    A = story.append
    CH = dict(what=1, how=2, index=3, attr=4, season=5, tv=6, cmp=7, scr=8, gal=9, bt=10, lim=11)

    # ===== 表紙 =====
    A(P(TITLE, "title"))
    A(P("オークション落札データから、作品の今の市場価格と数年後の価格の幅を推定するモデル", "sub"))
    A(P(f"対象: {n_art} 作家・落札 {n_lots:,} 件(1998〜{end_q.year} 年、Mutual Art)/ 予測の起点 {end_q} / "
        f"結果フォルダ {run_name} / 作成 {TODAY}", "sub"))
    A(Spacer(1, 10))
    A(table([["部", "章", "内容"],
             ["第 1 部 全体像", f"{CH['what']}・{CH['how']}", "このモデルで分かること・分からないこと、仕組みのイメージ、用語"],
             ["第 2 部 結果の見方", f"{CH['index']}〜{CH['gal']}", "作家の相場、作品の属性と価格、売る時期、1 作品の将来価格、類似作品、上昇トレンドの作品群、ギャラリーと価格"],
             ["第 3 部 どこまで信用できるか", f"{CH['bt']}・{CH['lim']}", "予測精度の検証、限界と使うときの注意"],
             ["付録", "A〜E", "数式と推定方法、データの処理、ファイルと関数、設定と実行手順、ギャラリーの Tier リスト"]],
            [0.24, 0.10, 0.66]))
    A(P(f"金額は USD(買い手手数料込みの落札価格)。円は 1 USD = {FX_REPORT} 円の一律レートで併記した。", "cap"))

    # ===== 第 1 部 =====
    part(A, "第 1 部 全体像", "数式を使わずに、何ができて何ができないかをまとめる")
    A(P(f"{CH['what']}. このモデルで分かること・分からないこと", "h1"))
    A(P(f"{CH['what']}.1 入力と出力", "h2"))
    A(table([["", "内容"],
             ["入力", "作家・種別(絵画・版画など)・サイズ・制作年・エディション数・売るオークションハウスと開催地"],
             ["出力", "① 今の市場価格の目安(中央値)と、同じ条件の作品の価格の幅<br/>"
                      "② 1〜5 年後の価格の見通し(中央値と 90% 範囲)<br/>"
                      "③ 購入価格を入れると、元本を確保できる確率と年率リターンの見込み"],
             ["使いどころ", f"作品の価格の目安と幅({CH['tv']} 章)、作家・作品の種類ごとの相場の向き({CH['index']}・{CH['cmp']}・{CH['scr']} 章)、"
                           f"売る時期({CH['season']} 章)"]], [0.16, 0.84]))
    A(P(f"{CH['what']}.2 主な結果", "h2"))
    lo_g, hi_g = drift_tab["growth_shrunk_y"].quantile([0.1, 0.9])
    items = [f"<b>種別が価格を最も大きく左右する</b>: 同じ作家・同じ時期でも、絵画は版画の約 {c.loc['medium=Painting','multiplier']:.0f} 倍。"
             f"エディション数が 10 倍になると約 {1-10**c.loc['log_edition','beta']:.0%} 安い({CH['attr']} 章)。",
             f"<b>売る時期で価格が変わる</b>: 4〜6 月と 10〜12 月が高く、7〜9 月が低い。7〜9 月と 10〜12 月では約 "
             f"{1-np.exp(se_[2]-se_[3]):.0%} の差({CH['season']} 章)。",
             f"<b>作家ごとの伸びはほとんど区別できない</b>: 多くの作家が年 {pct(lo_g)}〜{pct(hi_g)} の範囲で、全体の平均は年 {pct(mk_y)}"
             f"({CH['index']} 章)。",
             f"<b>同じ条件の作品でも価格の幅が大きい</b>: 例えば草間の絵画 100cm では、90% の作品が {usd_yen(g0.p5)} 〜 {usd_yen(g0.p95)} に入る"
             f"(約 {g0.p95/g0.p5:.0f} 倍の幅)。作品の出来・状態・来歴はモデルに入っていない({CH['tv']} 章)。"]
    if len(cmp_t):
        r0 = cmp_t.iloc[0]
        items.append(f"<b>作品の種類によって相場の動きが違う</b>: {r0.artist} の {r0.medium} {r0.size_cm:g}cm・{r0.creation_year:g} 年前後の作品は"
                     f"年 {pct(r0.growth_y)} で伸びており、作家全体(年 {pct(r0.model_growth_y)})と大きく違う({CH['cmp']}・{CH['scr']} 章)。")
    items.append(f"<b>ギャラリーの格・美術館収蔵が価格を押し上げる証拠は無い</b>: 伸びている作家が大手に移る・収蔵される、と読むのが自然({CH['gal']} 章)。")
    A(KeepTogether(bullets(items, "box")))
    A(P(f"{CH['what']}.3 どこまで信用できるか", "h2"))
    if bt_tot is not None:
        A(KeepTogether(bullets([
            f"過去の時点で作ったモデルで、その後の落札 {int(bt_tot['n']):,} 件を予測した答え合わせ({CH['bt']} 章)では、"
            f"実際の価格が予測の 90% 範囲に入った割合は {bt_tot['cov90']:.0%}(理想は 90%)。<b>価格の幅の見積もりはおおむね正しい</b>。",
            f"予測は平均して {pct(-bt_tot['bias'], 0)} 高めに出ており、5 年先ほど高めになる。",
            "<b>作家ごとの伸びの予測は当たっていない</b>(伸びを 0 とした予測と精度が同じ)。上昇トレンドの作品群の順位も、"
            "答え合わせでは予測力が確認できなかった。将来の値上がりは約束できない。",
        ], "box")))
    A(P(f"{CH['what']}.4 分からないこと", "h2"))
    A(KeepTogether(bullets([
        "作品の出来・モチーフ・状態・来歴・展覧会歴(実物の確認で上下させる)",
        "売れるかどうか、売れるまでの期間(不落札のデータを使っていない)",
        "相対取引(ギャラリー・個人間)の価格(オークション価格とみなしている)",
        "ブームや調整の到来(過去 15 年の平均的な伸びで延ばしている)",
        f"データが少ない作家(落札 {h3.MIN_LOTS} 件未満は対象外。少ない作家は他の作家の情報で補っている)",
    ])))
    A(PageBreak())

    A(P(f"{CH['how']}. 仕組みのイメージ", "h1"))
    A(P("モデルは 3 段階で価格を推定する。数式と推定方法は付録 A にまとめた。"))
    A(table([["段階", "やること", "例え"],
             ["① 作品の違いをならす", "落札価格を「誰の・いつの作品か」と「どんな作品か(種別・サイズ・制作年・ハウスなど)」に分ける。"
              "作品の違いを取り除いた、作家ごとの相場の高さを四半期ごとに出す(品質調整済み価格指数)。",
              "中古車の相場を、車種・年式・走行距離の違いをならして比べるのと同じ"],
             ["② 相場の流れを読む", "作家ごとの相場の推移から、季節による上下を除き、なめらかな流れと伸び(年率)を推定する。"
              "データが少ない作家の伸びは、全作家の平均に寄せる(当て推量を避ける)。", "株価のトレンド線を引くのに近い"],
             ["③ 将来の価格の幅を出す", "①の作品の条件と②の相場の見通しを組み合わせ、数年後の価格を「中央値と 90% 範囲」で出す。"
              "同じ条件でも作品ごとに価格が違う分(出来の差など)も幅に入れる。", "天気予報の「降水確率」のように幅で示す"]],
          [0.18, 0.54, 0.28]))
    A(P(f"{CH['how']}.1 用語", "h2"))
    A(table([["用語", "意味"],
             ["品質調整済み価格指数", "作品の種別・サイズなどの違いを取り除いた、作家ごとの相場の高さ。現在 = 100 で表す"],
             ["中央値 / 平均(mean)", "中央値 = 真ん中の値。平均は一部の高値に引っ張られて中央値より高くなるので、判断には中央値を使う"],
             ["90% 範囲", "同じ条件の作品のうち 90% が入る価格の幅。5% と 95% の点で表す"],
             ["伸び(ドリフト)", "相場の年率の伸び。データが少ない作家は全作家の平均に寄せて推定する"],
             ["季節効果", "四半期ごとの価格の上下。大型セールの 5 月・11 月が高く、夏が低い"],
             ["類似作品 / 作品群", f"入力した作品に近い作品の集まり({CH['cmp']} 章)/ 種別 × サイズ帯 × 制作年代の集まり({CH['scr']} 章)"],
             ["悲観シナリオ", "予測の伸びから誤差の分を割り引いた値。5 回に 1 回はこれを下回る"],
             ["バックテスト", "過去の時点で作ったモデルで、その後の実際の価格を予測して答え合わせすること"],
             ["Tier", "ギャラリーの格。Tier 1・Tier 2 は社内のリスト(付録 E)、それ以外は「リスト外」"],
             ["TV(Terminal Value)", "売却時点の価格。本資料では「将来の落札価格」と呼ぶ"]], [0.24, 0.76]))

    # ===== 第 2 部 =====
    part(A, "第 2 部 結果の見方", "作家の相場から、作品の種類・売る時期・ギャラリーまで")
    # 3. 相場
    A(P(f"{CH['index']}. 作家ごとの相場と伸び", "h1"))
    A(P("作品の違いをならした相場(品質調整済み価格指数)の推移と、5 年先までの見通し。作家ごとの図は結果フォルダの figures/artists/ にある。"))
    bands = []
    for a in m["trends"]:
        mu, v = h3.forecast_index(m, a, 20)
        bands.append((np.exp(-1.645 * np.sqrt(v[-1])), np.exp(1.645 * np.sqrt(v[-1]))))
    bands = np.array(bands)
    A(figure(os.path.join(FIG, "2_artist_index.png"),
             f"図 {CH['index']}-1 作家別の相場(現在 = 100、対数軸)。灰色の点と細線 = 四半期ごとの値(季節の上下を含む)、"
             "青の実線 = なめらかな流れ、青の破線と帯 = 5 年先までの見通しと 90% 範囲。"))
    A(discussion([
        "2021〜22 年に天井を付けて下がっている作家が多い(ロッカク、松山、小松、塩田、invader、加藤。名和は 2019 年、"
        "Indiana は 2018 年がピーク)。長く上がり続けているのは Hockney・Katz・草間。村上は 2000 年代から緩やかに下落、"
        "Warhol は 2008 年以降ほぼ横ばい。",
        f"見通しは『今の水準から、過去 {h3.DRIFT_WINDOW_Y} 年の平均的な伸びで延ばす』もの。直近の下落の勢いは一部しか反映されない。",
        f"5 年先の 90% 範囲は、作家の中央値でおおむね今の {np.median(bands[:,0]):.1f}〜{np.median(bands[:,1]):.1f} 倍(作家により "
        f"{bands[:,0].min():.2f}〜{bands[:,1].max():.1f} 倍)。これは相場全体の不確かさで、個々の作品の差はさらに上乗せされる。",
    ], "見方"))
    A(PageBreak())
    d = drift_tab.copy()
    top = d.sort_values("growth_raw_y", ascending=False).head(3)
    dist = d[(d.drift_shrunk_q - mk_q).abs() > 1.96 * d.drift_shrunk_se_q]
    A(figure(os.path.join(FIG, "3_drift.png"),
             f"図 {CH['index']}-2 作家別の伸び(年率)。灰色 = 作家のデータだけでの推定(95% 区間)、青 = 全作家の平均へ寄せた値(見通しに使用)。",
             width=0.85))
    A(discussion([
        "急に上がった作家も、平均へ寄せると平均近くになる: " +
        "、".join(f"{a}(単独 年 {pct(r.growth_raw_y)} → {pct(r.growth_shrunk_y)})" for a, r in top.iterrows()) +
        "。データの期間が短く誤差が大きいので、過去の急騰をそのまま将来に延ばす根拠が無い、という判断。",
        "平均と 95% で区別できる(はっきり強い・弱い)のは " +
        ("、".join(f"{a}(年 {pct(r.growth_shrunk_y)})" for a, r in dist.sort_values("growth_shrunk_y", ascending=False).iterrows())
         if len(dist) else "いない") + "。",
        f"伸びは推定に使う期間(今は直近 {h3.DRIFT_WINDOW_Y} 年)で大きく変わる。10 年にすると 2021 年以降の下落が効いて低く、"
        "全期間にすると高くなる。",
    ], "見方"))
    A(PageBreak())

    # 4. 属性
    A(P(f"{CH['attr']}. 作品の属性と価格", "h1"))
    A(P("同じ作家・同じ時期の作品で、属性によって価格が何倍違うか(全作家共通の値)。基準は版画・Christie's・米国・中くらいのサイズ。"
        "「作家による違い」が大きい項目は、作家ごとに倍率がかなり違う(モデルは作家ごとの値も持っている)。"))
    lab = [("medium=Painting", "絵画(版画と比べて)"), ("medium=Sculpture", "立体(同)"), ("medium=Work on Paper", "紙作品(同)"),
           ("log_size", "版画のサイズ 1% 増"), ("log_size x Painting", "絵画のサイズ 1% 増(上乗せ分)"), ("log_edition", "エディション数 1% 増"),
           ("log_age", "作品の古さ"), ("house=Sotheby's", "Sotheby's(Christie's と比べて)"), ("house=Phillips", "Phillips(同)"),
           ("house=SBI Art Auction", "SBI Art Auction(同)"), ("house=Mainichi Auction", "毎日オークション(同)"),
           ("place=Hong Kong", "香港(米国と比べて)"), ("place=Taiwan", "台湾(同)")]
    tau_lab = lambda t_: "大" if t_ >= 0.5 else "中" if t_ >= 0.25 else "小"
    rows = [["項目", "倍率", "作家による違い"]]
    for k, l in lab:
        if k in c.index:
            r = c.loc[k]
            val = f"{r.beta:+.2f}%" if k.startswith(("log_size", "log_edition")) else f"× {r.multiplier:.2f}"
            rows.append([l, val, tau_lab(r.tau_between_artist)])
    A(table(rows, [0.50, 0.25, 0.25], align_right=(1,)))
    A(figure(os.path.join(FIG, "1_beta_common.png"),
             f"図 {CH['attr']}-1 全作家共通の効果(青点と 95% 区間)と作家による違い(灰色の帯)。帯が広い項目ほど作家ごとに効果が違う。", width=0.85))
    A(discussion([
        f"<b>種別が最大の決め手</b>。絵画は版画の約 {c.loc['medium=Painting','multiplier']:.0f} 倍、立体は約 {c.loc['medium=Sculpture','multiplier']:.1f} 倍。"
        "ただし作家による違いが大きい。",
        f"<b>サイズ</b>: 版画は長辺が 1% 大きいと価格 +{c.loc['log_size','beta']:.2f}%、絵画は約 "
        f"+{c.loc['log_size','beta'] + c.loc['log_size x Painting','beta']:.2f}%。大きいほど伸びが加速する。",
        f"<b>エディション</b>: 10 倍になると約 {1-10**c.loc['log_edition','beta']:.0%} 安い。作家による違いは小さく、ほぼ共通の法則。",
        "<b>制作年</b>: 全体では弱いが、作家による違いが大きい(古いほど高い作家も、新しいほど高い作家もいる)。",
        f"<b>ハウス</b>: Sotheby's は Christie's とほぼ同じ、Phillips はやや低め、国内の SBI は × {c.loc['house=SBI Art Auction','multiplier']:.2f}・"
        f"毎日は × {c.loc['house=Mainichi Auction','multiplier']:.2f}。『ハウスが価格を上げる』というより『どの価格帯の作品がどのハウスに出るか』の差も含む。",
        "<b>入力の注意</b>: 制作年やハウスを空欄にすると「記録の無い作品の平均」や標準の条件で評価され、結果がかなり変わる。分かる範囲で必ず入れる。",
    ], "見方"))
    A(PageBreak())

    # 5. 季節
    A(P(f"{CH['season']}. 売る時期と価格(季節性)", "h1"))
    A(P("作品の違いとハウス・開催地をならした後でも、四半期ごとの価格の上下が残る。5 月・11 月の大型セールがある時期が高く、夏が低い。"
        "全作家共通の値として推定した。"))
    rows = [["四半期", "年平均と比べた価格", "95% 区間"]]
    qn = {"Q1": "1〜3 月", "Q2": "4〜6 月", "Q3": "7〜9 月", "Q4": "10〜12 月"}
    for q, r in seas.iterrows():
        rows.append([f"{q}({qn.get(q, '')})", pct(r.multiplier - 1), f"{pct(np.exp(r.effect_log-1.96*r.se)-1)} 〜 {pct(np.exp(r.effect_log+1.96*r.se)-1)}"])
    A(table(rows, [0.30, 0.30, 0.40], align_right=(1,)))
    A(figure(f_seas, f"図 {CH['season']}-1 四半期ごとの価格の上下(年平均 = 0)と 95% 区間。", width=0.8))
    A(discussion([
        f"7〜9 月と 10〜12 月の差は約 {1-np.exp(se_[2]-se_[3]):.0%}。売る時期を選べるなら、それだけで価格が 1〜2 割変わる。",
        "ただし大型セールの時期には良い作品が集まりやすいので、この差には『その時期に出る作品の質』も含まれる。",
        f"将来の価格の見通し({CH['tv']} 章)は、予測の起点と同じ四半期(今は {q_end} 四半期、{pct(np.exp(s_end)-1)})に売る前提。"
        f"7〜9 月に売るなら約 × {np.exp(se_[2]-s_end):.2f} になる。",
    ], "見方"))
    A(PageBreak())

    # 6. 1 作品の将来価格
    A(P(f"{CH['tv']}. 1 作品の将来価格の見方", "h1"))
    A(P(f"例として、草間彌生の絵画(100cm、1995 年制作)を Christie's 香港で売る場合を示す。購入価格は今の市場価格(中央値)とし、"
        f"手数料は購入時 {BUY_FEE:.0%}・売却時 {SELL_FEE:.0%} とした。"))
    rows = [["保有年数", "市場価格の中央値", "90% 範囲", "売却時の手取り(中央値)", "元本を確保できる確率", "年率リターン(中央値)"]]
    for _, r in res_b["table"].iterrows():
        rows.append([f"{int(r.year)} 年", yen(r['median']), f"{yen(r.p5)} 〜 {yen(r.p95)}", yen((1 - SELL_FEE) * r['median']),
                     "" if pd.isna(r.get("P_beat_cost")) else f"{r.P_beat_cost:.0%}",
                     "" if pd.isna(r.get("IRR_median")) else pct(r.IRR_median)])
    A(table(rows, [0.10, 0.17, 0.25, 0.17, 0.15, 0.16], align_right=(1, 3, 4, 5)))
    A(P(f"購入価格 {usd_yen(fair)}(取得コスト {yen(fair * (1 + BUY_FEE))})。元本を確保できる確率 = 売却時の手取りが取得コストを上回る確率。", "cap"))
    A(figure(f_tv, f"図 {CH['tv']}-1 同じ作品の将来の落札価格の分布(USD)。濃い帯 = 25〜75%、薄い帯 = 5〜95%、実線 = 中央値、破線 = 平均。", width=0.85))
    last = res_b["table"].iloc[-1]
    A(discussion([
        f"今の市場価格の中央値は {usd_yen(fair)}。ただし 90% 範囲は {usd_yen(g0.p5)} 〜 {usd_yen(g0.p95)} と約 {g0.p95/g0.p5:.0f} 倍の幅がある。"
        "モデルは作品の出来を知らないので、実物を見てこの幅のどこにあるかを判断する必要がある。",
        f"市場価格で買って 5 年保有すると、元本を確保できる確率は {last.P_beat_cost:.0%}、年率リターンの中央値は {pct(last.IRR_median)}。"
        f"手数料が往復で約 {1-(1-SELL_FEE)/(1+BUY_FEE):.0%} かかるので、相場の伸び(年 {pct(res_g['drift']['growth_shrunk_y'])})だけでは"
        "取り戻しにくい。<b>収益の源泉は『市場価格より安く仕入れられるか』</b>。",
        "平均(mean)は一部の高値に引っ張られて中央値の 1.5〜2 倍になる。判断には中央値と確率を使う。",
        f"購入価格が市場価格より安い(高い)場合は、その差の一部(推定 {rho:.0%})が売却時まで残るとして計算できる"
        "(ただし、自社が値付けした価格には作品の出来の情報が無いので、その場合は 0% とみなす)。",
    ], "見方"))
    A(PageBreak())

    comparables_section(A, m, CH["cmp"])
    screening_section(A, m, CH["scr"], CH["cmp"], CH["bt"])
    gallery_section(A, m, CH["gal"], es)

    # ===== 第 3 部 =====
    part(A, "第 3 部 どこまで信用できるか", "予測の答え合わせと、モデルの限界")
    backtest_section(A, CH["bt"])
    A(P(f"{CH['lim']}. 限界と使うときの注意", "h1"))
    A(P(f"{CH['lim']}.1 使うときの注意", "h2"))
    A(KeepTogether(bullets([
        "価格の目安は「この条件の平均的な作品」の値。実物の出来・状態・来歴で上下するので、実査の結果で調整する。",
        "将来の値上がりは約束できない。作家ごとの伸びの予測、上昇トレンドの作品群の順位は、答え合わせで予測力が確認できていない。",
        "5 年先の予測は平均して高めに出る。長期の見通しは控えめに見る。",
        "データの少ない作家(バックテスト未検証の作家)の数字は参考程度。",
        "入力の制作年・ハウス・エディション数は分かる限り入れる(空欄だと結果がかなり変わる)。",
    ], "box")))
    A(P(f"{CH['lim']}.2 モデルの限界と今後の課題", "h2"))
    A(table([
        ["限界", "影響", "今後の対応"],
        ["作家ごとの伸びの予測力が弱い", "ブーム・調整を外す。5 年先で約 15% 高めに出る", "長期の予測を伸び 0 に寄せる、落札率・出品数など市場の勢いの指標を加える"],
        ["作品の出来・モチーフ・来歴が入っていない", "同じ条件でも 20 倍前後の幅が残る", "モチーフの記録、実査の評価の取り込み"],
        ["不落札を使っていない", "売れた作品だけの価格なので高めに偏るおそれ。売れるまでの期間も分からない", "落札確率のモデルとの組み合わせ"],
        ["作品ごとのばらつきを作家ごとに 1 つで持っている", "大きい絵画では範囲が狭すぎ、小さい版画では広すぎる", "作家 × 種別 × サイズ帯で推定する"],
        [f"伸びの推定期間(直近 {h3.DRIFT_WINDOW_Y} 年)", "期間を変えると見通しが大きく変わる", "期間別の結果の併記"],
        ["季節効果が全作家共通・時間で一定", "日本中心の作家などは暦が違う", "地域別の季節効果"],
        ["売る四半期が予測の起点と同じ前提", f"{q_end} 四半期の上下が一律に乗る", "売る四半期を指定できるようにする"],
        ["相対取引の価格を使っていない", "オークション価格と相対価格の差が分からない", "自社の取引データで補正"],
        [f"作家が {n_art} 人", "伸び・ギャラリー効果の作家差が見分けにくい", "作家の追加"],
        ["原本データの誤り(制作年・種別)", "生年より前の制作年などが残る(生年 + 10 年より前は除外済み)", "原本の点検"],
    ], [0.34, 0.33, 0.33]))
    A(PageBreak())

    # ===== 付録 =====
    part(A, "付録", "技術的な詳細(数式・データ処理・コード・設定)")
    A(P("付録 A. 数式と推定方法", "h1"))
    A(P("A.1 作品の違いをならす(階層ヘドニック回帰)", "h2"))
    A(P("log RP<sub>i</sub> = α<sub>作家, 四半期</sub> + x<sub>i</sub>'(β + b<sub>作家</sub>) + ε<sub>i</sub>　　"
        "ε ~ N(0, σ²<sub>作家</sub>)、b<sub>作家</sub> ~ N(0, τ²)", "eq"))
    A(KeepTogether(bullets([
        "<b>α(作家 × 四半期)</b>: 基準の作品(版画・Christie's・米国・中央値サイズ)がその四半期にいくらで売れたか = 品質調整済み価格指数。",
        "<b>β(全作家共通)</b>: 種別・サイズ(2 乗項と種別ごとの傾き)・エディション・作品の古さ・ハウス・開催国の効果。",
        "<b>b(作家ごとのずれ)</b>: τ が小さい項目ほど全作家共通の値に寄る。データの少ない作家の係数は共通値に近づく(部分プーリング)。",
        f"推定: 罰則付き加重最小二乗(混合モデルの BLUP と同値)を疎行列で解き、τ と σ を EM 法で {h3.EM_ITER} 回更新。説明力 R² = {hed['R2']:.2f}。",
    ])))
    A(P("A.2 相場の流れ(状態空間モデル・Kalman フィルタ)", "h2"))
    A(P("観測: α<sub>t</sub> = μ<sub>t</sub> + s<sub>四半期(t)</sub> + e<sub>t</sub>　e<sub>t</sub> ~ N(0, r<sub>t</sub> + σ²<sub>irr</sub>)"
        "　(r<sub>t</sub> = α の推定分散)<br/>"
        "表示用(全期間): μ<sub>t</sub> = μ<sub>t-1</sub> + δ<sub>t-1</sub> + η<sub>t</sub>、δ<sub>t</sub> = δ<sub>t-1</sub> + ζ<sub>t</sub>(ローカル線形トレンド)<br/>"
        f"予測用(直近 {h3.DRIFT_WINDOW_Y} 年): μ<sub>t</sub> = μ<sub>t-1</sub> + δ + η<sub>t</sub>(ドリフト付きランダムウォーク)<br/>"
        "季節: s<sub>Q1</sub> + s<sub>Q2</sub> + s<sub>Q3</sub> + s<sub>Q4</sub> = 0(全作家共通・時間で一定)", "eq"))
    A(KeepTogether(bullets([
        "表示用と予測用を分けるのは、時間で変わるドリフトの最終値は誤差が大きすぎて作家差が出ないため。",
        f"作家ごとのドリフトは、作家間のばらつき τ を入れた重みで市場平均を取り、そこへ寄せる(DerSimonian–Laird の経験ベイズ)。"
        f"市場平均 {pct(mk_y)}/年、作家間のばらつき {4*tau_q:.3f}(log/年)。",
        f"分散パラメータは Kalman フィルタの対数尤度を Nelder–Mead で最大化。直近 {h3.DRIFT_WINDOW_Y} 年の観測四半期が {h3.MIN_Q_MLE} 未満の作家"
        f"({'・'.join(summ.index[summ.trend_params_fixed.astype(bool)]) or 'なし'})は他作家の中央値で固定。",
        f"季節効果: 表示用トレンドからの α の乖離を四半期ごとに精度加重平均して合計 0 に中心化し、トレンドと交互に {h3.SEAS_ITER} 回推定。"
        "予測には季節効果を足し戻し、その推定誤差も予測分散に加える。",
    ])))
    A(P("A.3 将来の価格の分布", "h2"))
    A(P("log TV<sub>h</sub> ~ N(m, s²)<br/>"
        "m = μ<sub>T+h</sub> + s<sub>四半期(T+h)</sub> + x*'(β + b<sub>作家</sub>)<br/>"
        "s² = Var(μ<sub>T+h</sub>)(相場の不確かさ) + Var(s)(季節効果の誤差) + Var(x*'β)(係数の誤差) + σ²<sub>作家</sub>(作品ごとのばらつき)", "eq"))
    A(KeepTogether(bullets([
        "中央値 = exp(m)、平均 = exp(m + s²/2)。",
        f"購入価格を入れたとき: 購入価格と今の市場価格の差のうち ρ が売却時まで残るとして分布を条件付ける。ρ は同じ作品の再販データから推定"
        f"(今の推定値 {rho:.2f})。",
        "売却コスト: 指定が無ければ、ハウス × 価格帯の買い手手数料率(データから推定)と売り手手数料 "
        f"{h3.SELLER_COMMISSION:.0%} から計算する。{CH['tv']} 章の例では自社の手数料 9% を使った。",
        "制作年は評価時点の作品の古さで固定(ヴィンテージ効果として扱う)。",
    ])))
    A(P("A.4 類似作品・作品群の平滑化", "h2"))
    A(P("類似作品(作品群)の log 落札価格を四半期ごとに平均し、季節効果を差し引いて A.2 と同じ Kalman 平滑化を当てる。観測誤差 = 四半期内の"
        "ばらつき ÷ 件数。水準の揺れの推定が 0 に張り付くと線が一直線になり誤差を小さく見積もるので、作家全体の中央値を下限にしている。"))

    A(P("付録 B. データの取り込みと処理", "h1"))
    A(KeepTogether(bullets([
        "<b>読む場所</b>: 原本ブックの「Mutual Art Raw Data」タブ。Data Sheet には人間判定 = False の行(対象外ハウス、本人作でない疑い、"
        "取り下げなど)が混ざるため使わない。【キャンバス】版のブックは【全実績】版と重複するので読まない。",
        "<b>整形</b>: 種別を Print / Painting / Work on Paper / Sculpture / Other に統一、サイズは縦・横の大きい方(cm)、制作年は "
        "'ca. 1980' '2019 - 2022' '1960s' などを数値化(範囲は中点、年代は +5)。",
        f"<b>モデルに入れる行</b>: 落札(RP &gt; 0)のみ。落札 {h3.MIN_LOTS} 件未満の作家は除外。サイズ 0 以下・{h3.SIZE_MAX:,.0f}cm 超、"
        f"エディション {h3.ED_MAX:,} 超、制作年が生年 + {h3.MIN_AGE_AT_CREATION} 年より前は入力ミスとして欠損扱い(欠損は 0 で埋めて欠損フラグを立てる)。",
        f"件数の少ないカテゴリは Other にまとめる(種別 {h3.MED_MIN} 件、ハウス {h3.HOUSE_MIN} 件、開催国 {h3.PLACE_MIN} 件未満)。",
    ])))
    rows = [["作家", "落札件数", "作品ごとのばらつき(log の sd)", "観測四半期(直近 15 年)", "備考"]]
    for a in hed["n_by_artist"].sort_values(ascending=False).index:
        r = summ.loc[a]
        rows.append([a, f"{int(r.n_sold):,}", f"{r.sigma_eps:.2f}", f"{int(r.n_quarters_window)}",
                     "トレンドの分散を他作家の中央値で固定" if r.trend_params_fixed else ""])
    A(table(rows, [0.26, 0.12, 0.20, 0.17, 0.25], align_right=(1, 2, 3)))
    A(P(f"作品ごとのばらつき = 同じ作家・同じ時期・同じ条件でも価格がどれだけ違うか。版画が多い作家ほど大きく、将来の価格の幅に直結する({CH['tv']} 章)。", "cap"))

    A(P("付録 C. 処理の流れとファイル", "h1"))
    A(P(f"Art_Pricing で python3 run_all.py 1 本で、取り込みからこの PDF までを順に実行し、結果を hedonic/results/&lt;日時&gt;/ にまとめる"
        f"(続けてほかの手法と手法の比較も実行し、最新の PDF を Art_Pricing/reports/ に集める)。"
        f"コード・データ・入力シートが前回から変わったときだけ新しいフォルダを作る。この PDF は {run_name} から作った。"))
    A(table([
        ["フォルダ(Art_Pricing/ の中)", "中身"],
        ["run_all.py", "一括実行。ふだんはこれだけ"],
        ["input/", "入力シートと設定(類似作品・スクリーニング・作品の予測・バックテストの条件)。全手法で共通"],
        ["data/", "原本(raw/)・取り込んだ作家別 CSV(clean/)・為替やギャラリーの一覧(reference/)。全手法で共通"],
        ["reports/", "最新の PDF(この解説・バックテスト・手法の比較・作品の予測など)。実行のたびに上書き"],
        ["common/code/", "共通のコード(フォルダ管理 paths.py・実行 run_method.py・取り込み ingest/・手法の比較・作品の予測)"],
        ["common/results/", "手法の比較・作品の予測の日付付き結果"],
        ["hedonic/ ・ hedonic_est/ ・ gradient_boosting/", "手法ごとの code/ と日付付きの results/"],
    ], [0.34, 0.66]))
    A(Spacer(1, 6))
    A(table([
        ["段", "スクリプト(hedonic/code/ 以下)", "やること", "出力(結果フォルダ内)"],
        ["0", "common/code/ingest/ingest_sheets.py・extract_galleries.py", "原本 Excel(data/raw/)の取り込み、ギャラリーの所属の取り出し(原本が変わったときだけ)",
         "data/clean/、data/reference/"],
        ["1", "model/fit.py(h3.py・calibrate.py)", "モデルの推定、係数・指数・季節効果・伸びの表と図", "model/、tables/、figures/"],
        ["2", "analysis/event_study.py", "所属・収蔵の前後の価格の動き", "event_study/"],
        ["3", "validation/backtest.py", "予測精度の検証", "backtest/"],
        ["4", "analysis/gallery_tier.py", "ギャラリーの Tier と価格", "gallery/"],
        ["5", "analysis/comparables.py", "類似作品のトレンド(input/類似作品_入力.xlsx)", "comparables/"],
        ["6", "analysis/screening.py", "上昇トレンドの作品群(input/作品群スクリーニング_入力.xlsx)", "screening/"],
        ["7", "report/build_report.py", "この PDF", "report/"],
        ["随時", "model/predict.py", "1 作品の将来価格(コマンド入力)", "predictions/"],
    ], [0.06, 0.30, 0.42, 0.22]))
    L = line_of
    A(table([
        ["ファイル", "主な関数(行)", "何をしているか"],
        ["model/h3.py", f"load_panel({L(h3.load_panel)})", "データの読み込み・除外・欠損処理・カテゴリ集約"],
        ["", f"fit_hedonic({L(h3.fit_hedonic)})", "A.1 作品の違いをならす"],
        ["", f"fit_indices({L(h3.fit_indices)}) / shrink_drift({L(h3.shrink_drift)})", "A.2 相場の流れ・季節効果・伸びの縮小"],
        ["", f"forecast_index({L(h3.forecast_index)}) / value_work({L(h3.value_work)})", "A.3 将来の価格の分布と投資指標"],
        ["model/calibrate.py", "buyer_premium / estimate_rho", "買い手手数料率と ρ の推定"],
        ["validation/backtest.py", f"artist_ranking({L(backtest.artist_ranking)}) / artist_findings({L(backtest.artist_findings)})",
         f"{CH['bt']} 章の作家別の順位と考察の自動生成"],
        ["analysis/comparables.py", "pick / smooth_and_forecast", f"{CH['cmp']} 章・A.4"],
        ["analysis/screening.py", "score_groups / major_groups", f"{CH['scr']} 章"],
        ["analysis/gallery_tier.py", "build_panel / estimate", f"{CH['gal']} 章"],
        ["common/code/paths.py / run_method.py", "new_run / fingerprint", "日付付き結果フォルダの管理と一括実行"],
    ], [0.24, 0.40, 0.36]))

    A(P("付録 D. 設定と実行手順", "h1"))
    A(table([
        ["設定(hedonic/code/model/h3.py 冒頭)", "値", "意味"],
        ["MIN_LOTS", f"{h3.MIN_LOTS}", "落札がこれ未満の作家はモデルから外す"],
        ["DRIFT_WINDOW_Y", f"{h3.DRIFT_WINDOW_Y}", "伸びを推定する直近年数(結果への影響が大きい)"],
        ["BASE", " / ".join(h3.BASE.values()), "倍率の基準"],
        ["SIZE_MAX / ED_MAX / MIN_AGE_AT_CREATION", f"{h3.SIZE_MAX:.0f}cm / {h3.ED_MAX} / {h3.MIN_AGE_AT_CREATION} 年", "入力ミスとみなす境界"],
        ["MED_MIN / HOUSE_MIN / PLACE_MIN", f"{h3.MED_MIN} / {h3.HOUSE_MIN} / {h3.PLACE_MIN}", "件数の少ないカテゴリを Other にまとめる境界"],
        ["SEASONAL / SEAS_ITER", f"{h3.SEASONAL} / {h3.SEAS_ITER}", "季節効果を使うか / 交互推定の回数"],
        ["SELLER_COMMISSION", f"{h3.SELLER_COMMISSION:.0%}", "売却コストの計算に使う売り手手数料(オークションで売る場合)"],
    ], [0.40, 0.22, 0.38]))
    A(Spacer(1, 6))
    A(table([
        ["手順", "やり方"],
        ["0. 場所", "コマンドは Art_Pricing で実行する(cd ~/Valuation/Art_Pricing)"],
        ["1. 原本を置く", "スプレッドシートから「ダウンロード &gt; Microsoft Excel」し、Art_Pricing/data/raw/&lt;新しいフォルダ名&gt;/ に置く(名前順で最後のフォルダを使う)"],
        ["2. 入力シート", "input/類似作品_入力.xlsx(見たい作品)、input/作品群スクリーニング_入力.xlsx(対象作家と条件)"],
        ["3. 一括実行(約 15 分)", "python3 run_all.py(変更があった手法だけ実行。やり直すなら --force、手法だけなら python3 run_all.py hedonic)"],
        ["4. 読む", "reports/ に最新の PDF が集まる"],
        ["(随時) 1 作品の将来価格", "input/作品の予測_入力.xlsx に入れて run_all.py(4 手法を並べた reports/作品の予測.pdf)。ヘドニックだけなら python3 hedonic/code/model/predict.py --artist \"Yayoi Kusama\" --medium Painting --size-cm 100 --house \"Christie's\" "
         "--place \"Hong Kong\" --creation-year 1995 --horizon 5"],
        ["(設定)", "バックテスト: input/backtest_config.json"],
    ], [0.26, 0.74]))

    tiers_p = os.path.join(paths.REF, "gallery_tiers.csv")
    if os.path.exists(tiers_p):
        A(P(f"付録 E. ギャラリーの Tier リスト({CH['gal']} 章)", "h1"))
        tl = pd.read_csv(tiers_p)
        t1, t2 = tl[tl.tier == 1]["gallery"].tolist(), tl[tl.tier == 2]["gallery"].tolist()
        rows = [["", f"Tier 1({len(t1)} 軒)", "", f"Tier 2({len(t2)} 軒)"]]
        for i in range(max(len(t1), len(t2))):
            rows.append([f"{i + 1}" if i < len(t1) else "", t1[i] if i < len(t1) else "", f"{i + 1}" if i < len(t2) else "",
                         t2[i] if i < len(t2) else ""])
        A(table(rows, [0.06, 0.40, 0.06, 0.48]))
        A(P("出典: 原本 Excel の「Museum Gallery Info」シート(data/reference/gallery_tiers.csv)。ここに無いギャラリーは「リスト外」。"
            "照合はギャラリー名の単語の一致で行う(例: SCAI THE BATHHOUSE → SCAI、KOTARO NUKAGA → Kotaro Nukaga)。", "cap"))

    PDF = os.path.join(paths.out("report"), f"Art_Pricing_モデル解説_{run_name}.pdf")
    doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=16 * mm, title=TITLE, author="Art_Pricing")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"[out] {PDF}")


if __name__ == "__main__":
    build()
