# -*- coding: utf-8 -*-
"""
発表資料(A4 2 枚): これまでの考察の要点と使い方の示唆
====================================================
    cd Art_Pricing && python3 common/code/presentation.py      → reports/発表資料.pdf
文章と数字は 2026-11-16 時点の結果(下の RUNS)から手で選んだもの。結果を更新したら文章の数字も見直す。
図は RUNS の結果フォルダから取る(作品の予測の図だけ、この資料用に predictions.csv から描き直す)。
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

os.environ.setdefault("ART_PRICING_METHOD", "common")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                       # noqa: E402
import fit                                         # noqa: E402  (フォント・色)
import build_report as br                          # noqa: E402
from reportlab.lib.styles import ParagraphStyle    # noqa: E402
from reportlab.lib import colors                   # noqa: E402
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Table, TableStyle, Image, Spacer,  # noqa: E402
                                PageBreak, KeepTogether)
from reportlab.lib.pagesizes import A4             # noqa: E402
from reportlab.lib.units import mm                 # noqa: E402

P_ = paths.PROJECT
RUNS = {"hedonic": "hedonic/results/2026-11-16_1438", "common": "common/results/2026-11-16_1520"}
FIG = {"backtest": f"{RUNS['hedonic']}/backtest/backtest.png",
       "comparables": f"{RUNS['hedonic']}/comparables/01_Yayoi_Kusama_Painting_100cm_1995.png",
       "comparison": f"{RUNS['common']}/comparison/comparison.png",
       "pred_csv": f"{RUNS['common']}/predictions/predictions.csv"}
OUT = os.path.join(paths.REPORTS, "発表資料.pdf")

F = br.FONT; INK, MUTED = br.INK, br.MUTED
ACCENT = colors.HexColor("#2a78d6")
ST = {
    "title": ParagraphStyle("t", fontName=F, fontSize=15, leading=19, textColor=INK, wordWrap="CJK"),
    "sub": ParagraphStyle("s", fontName=F, fontSize=8, leading=11, textColor=MUTED, wordWrap="CJK", spaceAfter=3),
    "h": ParagraphStyle("h", fontName=F, fontSize=10.5, leading=14, textColor=ACCENT, wordWrap="CJK", spaceBefore=5, spaceAfter=2),
    "b": ParagraphStyle("b", fontName=F, fontSize=8.3, leading=12, textColor=INK, wordWrap="CJK"),
    "li": ParagraphStyle("li", fontName=F, fontSize=8.3, leading=12, textColor=INK, wordWrap="CJK", leftIndent=9, bulletIndent=1),
    "cap": ParagraphStyle("c", fontName=F, fontSize=7, leading=9.5, textColor=MUTED, wordWrap="CJK", spaceAfter=2),
    "box": ParagraphStyle("x", fontName=F, fontSize=8.6, leading=12.5, textColor=INK, wordWrap="CJK", leftIndent=9, bulletIndent=1),
    "cell": ParagraphStyle("ce", fontName=F, fontSize=7.6, leading=10, textColor=INK, wordWrap="CJK"),
    "cellh": ParagraphStyle("ch", fontName=F, fontSize=7.6, leading=10, textColor=MUTED, wordWrap="CJK"),
}
W = A4[0] - 30 * mm


def p(t, st="b"):
    return Paragraph(t.translate(br.GLYPH), ST[st])


def lis(items, st="li"):
    return [Paragraph(t.translate(br.GLYPH), ST[st], bulletText="•") for t in items]


def img(path, width):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    return Image(path, width=width, height=width * ih / iw)


def boxed(flows, bg="#eef4fc", border="#2a78d6"):
    t = Table([[flows]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.2, colors.HexColor(border)),
                           ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def tab(rows, widths, right=()):
    data = [[Paragraph(str(c).translate(br.GLYPH), ST["cellh" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths])
    sty = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#e6e5e0")),
           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    t.setStyle(TableStyle(sty))
    return t


def side(a, b, ca, cb, ratio=0.5):
    wa, wb = W * ratio - 3 * mm, W * (1 - ratio) - 3 * mm
    t = Table([[img(a, wa), img(b, wb)], [p(ca, "cap"), p(cb, "cap")]], colWidths=[W * ratio, W * (1 - ratio)])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0)]))
    return t


def pred_figure(path):
    """3 作品の 3 年後の範囲: ヘドニック・勾配ブースティング・エスティメート入力(上中下)。"""
    d = pd.read_csv(os.path.join(P_, FIG["pred_csv"]))
    d = d[d["年後"] == 3]
    show = [("ヘドニック", "ヘドニック", fit.C_SERIES), ("勾配ブースティング", "勾配ブースティング", "#c98a1b"),
            ("ヘドニック + エスティメート(入力あり・上)", "+エスティメート 上(×1.3)", "#5b3a9e"),
            ("ヘドニック + エスティメート(入力あり・中)", "+エスティメート 中", "#5b3a9e"),
            ("ヘドニック + エスティメート(入力あり・下)", "+エスティメート 下(×0.7)", "#5b3a9e")]
    works = [("Yayoi Kusama", "草間 絵画 100cm 1995 年\n(エスティメート $1.0M〜1.5M)"),
             ("Takashi Murakami", "村上 版画 60cm ed.300\n($2k〜3k)"),
             ("David Hockney", "ホックニー 版画 90cm ed.50\n($12k〜18k)")]
    fmt = FuncFormatter(lambda v, _: f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}")
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.7), sharey=True)
    for ax, (a, title) in zip(axes, works):
        g = d[d["作家"] == a].set_index("手法")
        for i, (n, lab, c) in enumerate(show[::-1]):
            if n not in g.index:
                continue
            r = g.loc[n]; light = "上" in lab or "下" in lab
            ax.plot([r.p5, r.p95], [i, i], color=c, lw=1.2, alpha=0.5 if light else 1)
            ax.plot([r.p25, r.p75], [i, i], color=c, lw=6, alpha=0.25 if light else 0.55, solid_capstyle="butt")
            ax.plot(r.p50, i, "^" if "上" in lab else "v" if "下" in lab else "o", color=c if light else "white", mec=c, mew=1.8, ms=6)
            lab_v = f"{r.p50/1e6:.2f}M" if r.p50 >= 1e6 else f"{r.p50/1e3:.1f}k"
            ax.text(r.p50, i + 0.3, lab_v, ha="center", fontsize=7, color=fit.C_TEXT2)
        ax.set_xscale("log"); ax.xaxis.set_major_formatter(fmt); ax.grid(axis="x", color=fit.C_GRID)
        ax.set_title(title, loc="left", fontsize=8.5); ax.tick_params(labelsize=7.5); ax.set_ylim(-0.6, len(show) - 0.2)
    axes[0].set_yticks(range(len(show))); axes[0].set_yticklabels([s[1] for s in show[::-1]], fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def build():
    import tempfile
    tmp = os.path.join(tempfile.mkdtemp(), "作品の予測.png")      # この資料用の図(一時ファイル)
    os.makedirs(paths.REPORTS, exist_ok=True)
    pred_figure(tmp)
    s = []; A = s.append
    # ---------------- 1 枚目 ----------------
    A(p("アート作品の価格モデル: 分かったことと使い方", "title"))
    A(p("Art_Pricing ・ 19 作家・約 6.9 万件のオークション落札(1976〜2026 年) ・ 2026 年 11 月 16 日時点の結果", "sub"))
    A(boxed(lis([
        "<b>データだけで出せる価格は、典型的に 2.5 倍ずれる。</b>ただし「90% の範囲」は実際に 86% 当たっており、幅は信頼できる。",
        "<b>作家ごとの将来の伸びは当てられない。</b>予測の精度は「今の水準のまま」と同じ。上がる作家・作品群を事前に選ぶ力は確認できなかった。",
        "<b>オークションハウスのエスティメートを入れると誤差は半分</b>になるが、その差のほとんどは絵そのものを見た目利きの情報。"], "box")))
    A(p("1. モデルの仕組み", "h"))
    A(KeepTogether(lis([
        "<b>ヘドニック回帰</b>(重回帰): 落札価格を種別・サイズ・制作年・エディション・ハウス・開催地で説明し、作品の違いをならして"
        "「作家ごとの相場の指数」を作る。価格は買い手手数料込みの USD。",
        "<b>状態空間モデル</b>(Kalman フィルタ): 指数のノイズを除いて流れを取り出し、1〜5 年先を範囲付きで予測。"
        "作家ごとの伸びは市場平均へ縮めて使う(市場平均 <b>+2.3%/年</b>、直近 15 年)。",
        "1 作品について「平均的な作品ならいくらか」と、その 50%・90% の範囲を出す。"])))
    A(p("2. どこまで当たるか(過去の時点から予測して答え合わせ)", "h"))
    sec2 = lis([
        "2014・2017・2020 年末の時点のデータだけで推定し、その後 5 年の落札 <b>62,644 件</b>を予測。"
        "90% 範囲の的中 <b>86%</b>、予測はやや高め(<b>−8%</b>)。",
        "誤差(log)<b>0.95</b> は「成長なし」の予測(0.95)と同じ = 作家ごとの伸びの予測には力が無い。",
        "外れの原因は相場のブームと急落(六角 +659%、Indiana −47%、Invader)。データの年数が長い作家ほど当たる。"])
    wr = 0.5
    t = Table([[sec2, [img(os.path.join(P_, FIG["backtest"]), W * wr - 2 * mm),
                       p("図 1 答え合わせ。① 範囲の的中率は目安の帯の中。② 予測の偏り。③ モデル(青)と成長なし(灰)の誤差は同じ。"
                         "④ 元本を確保できる確率の予測と実際。", "cap")]]], colWidths=[W * (1 - wr), W * wr])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (0, 0), 4 * mm), ("RIGHTPADDING", (1, 0), (1, 0), 0)]))
    A(t)
    A(p("3. 相場を動かすもの", "h"))
    A(KeepTogether(lis([
        "<b>ギャラリーの格</b>: Tier1 に所属しても価格が上がる証拠は無い(Tier1 − リスト外 −18%、統計的に差なし)。移籍の前後で伸びも加速しない。",
        "<b>類似作品</b>: 作家全体の指数は作品群の違いを平均してしまう。草間の 1990 年代の 100cm 前後の絵画は +19%/年、村上の版画は下落。",
        "<b>作品群のスクリーニング</b>: 草間は 41 群中 27 群が悲観シナリオでも上昇、村上は主力(版画・絵画の主力サイズ)が全て下降。"
        "ただし 5 年前の時点で同じ方法で選んだ上位群は、その後よく伸びたわけではない(予測力は未確認)。"])))
    A(Spacer(1, 3))
    A(img(os.path.join(P_, FIG["comparables"]), W * 0.86))
    A(p("図 2 類似作品のトレンド(草間 絵画 100cm・1995 年前後)。灰 = 草間の全落札、橙 = 類似作品とその平滑線・予測(+19%/年)、"
        "緑 = 小さめの近年の絵画、青 = 作家全体のモデル(+2.9%/年)。同じ作家でも作品群で伸びが大きく違う。", "cap"))
    A(PageBreak())
    # ---------------- 2 枚目 ----------------
    A(p("4. ほかの手法との比較とエスティメート", "h"))
    A(tab([["手法(同じ 62,644 件で答え合わせ)", "誤差(log)", "90% 範囲の的中", "ひとこと"],
           ["ヘドニック(今のモデル)", "0.95", "86%", "範囲が正直。伸びは市場平均程度"],
           ["勾配ブースティング(機械学習)", "0.87", "72% → 補正で 90%", "今の水準は少し良い。将来は延ばせない"],
           ["+ エスティメート(ヘドニック / 勾配ブースティング)", "0.45 / 0.43", "91% / 81%", "誤差が半分。出品中の作品だけに使える"],
           ["エスティメート込みで学習、入力なし", "1.45 / 1.18", "46% / 85%", "使えない(エスティメート無しの安い落札に引っ張られる)"]],
          [0.38, 0.12, 0.17, 0.33], right=(1, 2)))
    A(Spacer(1, 3))
    A(img(os.path.join(P_, FIG["comparison"]), W * 0.92))
    A(p("図 3 手法の比較。① 誤差 ② 90% 範囲の的中率 ③ 何年後の予測か別の誤差(エスティメートを入れた 2 つが下)。", "cap"))
    A(KeepTogether(lis([
        "<b>エスティメートだけ</b>(中点 × 作家ごとの上振れ)でも誤差 <b>0.40</b>。モデルを足しても 0.385 で、上乗せは約 4%。",
        "題名・素材・サインをモデルに足しても 0.85 → 0.80 で、エスティメートとの差の <b>1 割</b>しか埋まらない。"
        "残りは出来・状態・来歴など、絵を見て分かる情報 = <b>目利き</b>。",
        "自社でエスティメートを付けても、ずれが ±35% 程度なら誤差 0.49 で十分役立つ。2.7 倍ずれると入れない場合と同じ。",
        "落札がエスティメートを上回るかどうか(相場の熱)で作家の伸びを予測しても、「伸びゼロ」の予測に勝てなかった。"])))
    A(p("5. 1 作品の予測の例(3 年後、手数料込みの落札価格)", "h"))
    A(img(tmp, W))
    A(p("図 4 ○ 中央値、太線 50% 範囲、細線 90% 範囲。エスティメート(Claude が類似の落札から仮置き)を入れると範囲が大きく狭まり、"
        "中央値はエスティメートに比例して動く(エスティメート 1 割の違いが予測の約 0.8 割)。", "cap"))
    A(p("6. どう使うか(示唆)", "h"))
    A(boxed(lis([
        "<b>「当てる道具」ではなく「基準線と幅の道具」として使う。</b>"
        "平均的な作品ならいくらか、どこまでぶれうるかを示し、仕入れ上限や提案価格が範囲のどこにあるかを確認する。",
        "<b>仕入れ(出品中の作品)</b>はエスティメート込みのモデルで判断する。担当者の評価がモデルの基準線から大きく離れたら、その理由を記録する。",
        "<b>在庫の評価・顧客への説明</b>はエスティメートなしのヘドニックと勾配ブースティングを並べる。"
        "将来の伸びは市場平均(+2〜3%/年)が前提で、手数料の往復(約 2 割)を市場平均の伸びだけで取り戻すには約 8 年かかる。"
        "作家ごとの値上がりは約束せず、範囲で説明する。",
        "<b>作品群のスクリーニング・類似作品は「仮説出し」まで。</b>ギャラリーの格を値上がりの根拠にしない。",
        "<b>次の一手</b>: 作品の画像と、自社の目利き(担当者が付けた評価)の記録をデータにして、"
        "モデルで埋まらない差をどこまで縮められるか・誰の見立てが当たるかを測る。"], "box"), bg="#f4f1fa", border="#5b3a9e"))

    def on_page(c, doc):
        c.saveState(); c.setFont(F, 7); c.setFillColor(MUTED)
        c.drawString(15 * mm, 8 * mm, "Art_Pricing 発表資料 ・ 詳しい数字は reports/ のモデル解説・手法の比較・作品の予測")
        c.drawRightString(A4[0] - 15 * mm, 8 * mm, f"{doc.page} / 2"); c.restoreState()
    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=12 * mm, bottomMargin=13 * mm,
                            title="アート作品の価格モデル: 分かったことと使い方", author="Art_Pricing")
    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    print(f"[out] {OUT}")


if __name__ == "__main__":
    build()
