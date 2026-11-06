# -*- coding: utf-8 -*-
"""
Art_Pricing のモデル解説 PDF を作る(hedonic_3 モデル)
=================================
    python3 code/run_all.py                # 通常はこちら(推定・検証の後にこの PDF まで作る)
    python3 code/report/build_report.py    # 単独: results/ の最新フォルダの結果から作り直す
    -> results/<日時>/report/Art_Pricing_モデル解説_<日時>.pdf

表・数値は結果フォルダの CSV と model.pkl から読む(推定し直したら再実行すれば数値が追従する)。
考察の文章のうち、データを見て書いた定性的な記述(ピークの時期など)は手で更新すること。
7 章の作家別の考察は backtest.artist_findings が結果から自動で書く(モデルを変えて再実行すれば文章も変わる)。
"""
import os, sys, json, inspect, tempfile, datetime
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths                                    # noqa: E402
import h3, fit, predict, event_study, backtest  # noqa: E402

TODAY = datetime.date.today().isoformat()
TITLE = "Art_Pricing 作品価格モデル 解説(hedonic_3)"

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
    "box":   ParagraphStyle("box", fontName=FONT, wordWrap="CJK", fontSize=9.3, leading=15, textColor=INK, leftIndent=12,
                            bulletIndent=2, spaceAfter=3),
}
W = A4[0] - 36 * mm
H_MAX = 205 * mm


# HeiseiKakuGo に無い字形を置き換える(en dash・マイナス記号は空白に、~ は上付きの波線になる)
GLYPH = str.maketrans({"–": "-", "−": "-", "~": "～"})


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


# ---------------- 7 章: バックテスト ----------------
def backtest_section(A):
    BT = paths.out("backtest")
    path = os.path.join(BT, "lots.csv")
    A(P("7. バックテスト(予測精度の検証)", "h1"))
    if not os.path.exists(path):
        A(P("この結果フォルダにバックテストの結果(backtest/lots.csv)が無いため省略。"))
        A(PageBreak())
        return
    cfg = json.load(open(backtest.CONFIG, encoding="utf-8"))
    lots = pd.read_csv(path)
    h3.MIN_LOTS = int(cfg["min_lots"])
    t = backtest.artist_ranking(lots, h3.load_panel(verbose=False))
    tot = backtest.summarize(lots)
    H = cfg["horizon_years"]

    A(P("7.1 方法", "h2"))
    A(P(f"予測起点 {'・'.join(cfg['origins'])} のそれぞれについて、<b>その時点までのデータだけ</b>でモデル全体"
        f"(指数・属性係数・季節効果・手数料・ρ)を推定し直し、起点の後 1〜{H} 年に実際に売れた作品 "
        f"{int(tot['n']):,} 件を作品属性から予測して答え合わせした。対象は起点の時点で落札 {cfg['min_lots']} 件以上の作家。"
        "設定は code/validation/backtest_config.json で変えられる。"))

    A(P("7.2 全体の結果", "h2"))
    rows = [["項目", "結果", "合格の目安", "判定"]]
    for k, v, g, ok in backtest.judge(tot, cfg["criteria"]):
        rows.append([k, v, g, "合格" if ok else "不合格"])
    A(table(rows, [0.34, 0.26, 0.24, 0.16]))
    A(P(f"素朴な予測は 2 種類: 「成長なし」(属性で今の適正価格を出し、値動きは 0。誤差 {tot['mae_flat']:.2f})と"
        f"「作家の直近 2 年の中央値」(属性を見ない。誤差 {tot['mae_naive']:.2f})。モデルの誤差は {tot['mae']:.2f}。"
        "前者との差は作家ごとの成長率の予測力、後者との差は属性による価格づけの効果を表す。", "cap"))
    fig_path = os.path.join(BT, "backtest.png")
    if os.path.exists(fig_path):
        A(figure(fig_path, "図: バックテストの結果(backtest/backtest.png)"))

    A(PageBreak())
    A(P("7.3 作家別: データ数・データの年数・的中率の順位", "h2"))
    A(P(f"順位はそれぞれ、データ数 = モデルに入る落札件数の多い順、データの年数 = 最初から最新の落札までの期間の長い順、"
        f"的中率 = 90% 範囲の的中率が {backtest.COV_TARGET:.0%} に近い順。偏りは実際の価格が予測より何 % 高かったか"
        "(マイナスは予測が高すぎた)。「–」はバックテスト未検証。"))
    r = lambda x: "–" if pd.isna(x) else f"{int(x)}"
    rows = [["作家", "データ数", "年数", "的中率", "落札件数", "年数(最初の年)", "答え合わせ", "90% 的中率", "偏り"]]
    for a, x in t.iterrows():
        rows.append([a, r(x.rank_lots), r(x.rank_years), r(x.rank_cov), f"{int(x.lots):,}",
                     f"{x.years:.1f} 年({x['first'].year})", "–" if pd.isna(x.n_test) else f"{int(x.n_test):,}",
                     "–" if pd.isna(x.cov90) else f"{x.cov90:.1%}", "–" if pd.isna(x.bias) else pct(x.bias, 0)])
    rows[0][1:4] = ["データ数の順位", "年数の順位", "的中率の順位"]
    A(table(rows, [0.22, 0.08, 0.08, 0.08, 0.09, 0.14, 0.11, 0.11, 0.09], align_right=(1, 2, 3, 4, 6, 7, 8)))
    A(Spacer(1, 6))
    A(discussion(backtest.artist_findings(t, cfg["criteria"], cfg["min_lots"]),
                 "考察(結果から自動生成。モデルを変えて backtest.py を再実行すると更新される)"))
    A(P("作家別の明細(起点ごとの偏りを含む)は結果フォルダの backtest/artists.csv。", "cap"))
    A(PageBreak())


# ---------------- 本文 ----------------
def build():
    m = predict.load_model()
    OUT, FIG, ES = paths.out("tables"), paths.out("figures"), paths.out("event_study")
    run_name = os.path.basename(paths.run_dir())
    common = pd.read_csv(os.path.join(OUT, "beta_common.csv"), index_col=0)
    summ = pd.read_csv(os.path.join(OUT, "artist_summary.csv"), index_col=0)
    seas = pd.read_csv(os.path.join(OUT, "seasonal.csv"), index_col=0)
    es_sum = pd.read_csv(os.path.join(ES, "event_study_detrended_summary.csv"), index_col=0)
    es_g = pd.read_csv(os.path.join(ES, "event_study_gallery.csv"))
    es_m = pd.read_csv(os.path.join(ES, "event_study_museum.csv"))
    es_g_ev = pd.read_csv(os.path.join(ES, "event_study_gallery_events.csv"))
    es_m_ev = pd.read_csv(os.path.join(ES, "event_study_museum_events.csv"))

    hed = m["hed"]
    n_lots, n_art = int(hed["n_by_artist"].sum()), len(hed["artists"])
    end_q = m["end_q"]
    mk_q, tau_q = m["market"]["drift_market_q"], m["market"]["tau_drift_q"]
    mk_y = np.exp(4 * mk_q) - 1
    se_ = np.asarray(m["seasonal"])
    q_end = end_q.quarter
    s_end = se_[q_end - 1]

    tmp = tempfile.mkdtemp()
    f_seas = os.path.join(tmp, "seasonal.png"); plot_seasonal(m, f_seas)

    # TV の例(旧版と同じ作品)
    ex = dict(artist="Yayoi Kusama", medium="Painting", size_cm=100, house="Christie's", place="Hong Kong",
              horizon_y=5, creation_year=1995)
    buy = 500_000
    res_g = h3.value_work(m, **ex)
    res_b = h3.value_work(m, **ex, buy_price=buy)
    f_tv = os.path.join(tmp, "tv.png")
    predict.plot_tv(res_b, "Yayoi Kusama / Painting 100cm / Christie's Hong Kong  TV 分布(USD)", f_tv)
    tg, tb = res_g["table"], res_b["table"]

    story = []
    A = story.append

    # ===== 表紙・要約 =====
    A(P(TITLE, "title"))
    A(P("階層ヘドニック回帰 × 状態空間トレンド(季節効果つき)による Terminal Value(TV)分布の推定", "sub"))
    A(P(f"対象: {n_art} 作家・落札 {n_lots:,} 件(Mutual Art Raw Data、人間判定 = True)/ "
        f"予測起点 {end_q} / 作成 {TODAY}", "sub"))
    A(Spacer(1, 8))
    A(P("要約", "h1"))
    drift_tab = m["drift"]
    lo_g, hi_g = drift_tab["growth_shrunk_y"].quantile([0.1, 0.9])
    sig_lo, sig_hi = hed["sigma_a"].min(), hed["sigma_a"].max()
    A(KeepTogether(bullets([
        "<b>目的</b>: 作家・Medium・サイズ・制作年・ハウスなどを入力すると、その作品の h 年後の落札価格(TV)の"
        "確率分布と、mean・中央値・分位点・投資指標(割引後純 TV、購入価格を上回る確率、IRR)を返す。",
        f"<b>モデル①(ヘドニック)</b>: 全作家を 1 本で推定し、全作家共通の係数(マクロ)と作家ごとの係数を同時に出す。"
        f"作家ごとの係数はデータが少ないほど共通値に寄る(部分プーリング)。説明力 R² = {hed['R2']:.2f}。",
        f"<b>モデル②(時系列)</b>: ①で作品の質の違いを取り除いた「作家×四半期の価格指数」から、"
        f"<b>全作家共通の四半期季節効果</b>を取り除き、Kalman フィルタで直近 {h3.DRIFT_WINDOW_Y} 年の成長率(ドリフト)を推定。"
        f"作家単独の推定は誤差が大きいため市場平均({pct(mk_y)}/年)へ縮小する。予測には季節効果を足し戻すので、"
        "予測線は SARIMA の予測のように四半期ごとに上下する。",
        "<b>モデル③(TV 分布)</b>: ①の作品属性効果と②の指数予測を合成し、対数正規分布として TV を出す。",
        f"<b>主な発見</b>: (1) Painting は Print の約 {common.loc['medium=Painting','multiplier']:.0f} 倍、"
        f"エディション 10 倍で約 {1-10**common.loc['log_edition','beta']:.0%} 安いなど、属性効果は安定して推定できる。"
        f"(2) <b>季節性がはっきりある</b>: 品質調整後でも Q2 {pct(np.exp(se_[1])-1)}・Q4 {pct(np.exp(se_[3])-1)}・"
        f"Q3 {pct(np.exp(se_[2])-1)}(5 月・11 月の大型セールと夏枯れ)。Q3 と Q4 では約 "
        f"{1-np.exp(se_[2]-se_[3]):.0%} の差。"
        f"(3) 作家ごとの成長率はデータからほとんど区別できず、大半が年 {pct(lo_g)}〜{pct(hi_g)} に収まる。"
        f"(4) 作品固有のばらつきが大きく(log の sd {sig_lo:.2f}〜{sig_hi:.2f})、mean は中央値の 1.5〜2 倍に膨らむため、"
        "投資判断は mean 単独でなく確率・IRR を併用すべき。"
        "(5) ギャラリー所属・美術館収蔵に『価格を一段押し上げる』効果は現データでは確認できず、モデルには入れていない。",
    ])))
    A(P(f"前版(2026-10-20)からの変更点は付録 D にまとめた。主な変更は季節効果の導入と、図 2 の横軸を作家ごとに"
        f"最初のデータからにした点である。", "body"))
    A(PageBreak())

    # ===== 1. 全体の流れ =====
    A(P("1. 全体の流れ", "h1"))
    A(P("python3 code/run_all.py 1 本で、取り込みからこの PDF までを順に実行し、結果を results/&lt;日時&gt;/ に"
        "まとめる。コードかデータが前回から変わったときだけ新しいフォルダを作る。"
        f"この PDF は結果フォルダ {run_name} から作った。"))
    A(table([
        ["段", "スクリプト(code/ 以下)", "やること", "出力"],
        ["0", "ingest/ingest_sheets.py", "Excel(Google スプレッドシートのダウンロード、data/raw/)から Raw Data タブを読み、"
         "人間判定 = True の行だけを分析用の形に整える(原本が変わったときだけ)", "data/clean/&lt;作家&gt;.csv"],
        ["1", "model/fit.py", "モデル①②を推定し、係数表・指数・季節効果・ドリフト・図を保存",
         "model/model.pkl、tables/ の CSV、figures/(作家別は figures/artists/)"],
        ["2", "analysis/event_study.py", "ギャラリー所属・美術館収蔵の前後で価格がどう動くかを検証(モデル本体には未使用)",
         "event_study/"],
        ["3", "validation/backtest.py", "過去時点までで推定し、その後の落札で答え合わせ(7 章)", "backtest/"],
        ["4", "report/build_report.py", "この PDF を結果フォルダの CSV・図から作る", "report/Art_Pricing_モデル解説_&lt;日時&gt;.pdf"],
        ["随時", "model/predict.py", "入力作品の TV 分布と投資指標を計算(コマンド入力)", "predictions/"],
        ["随時", "proposal/make_proposal.py", "data/proposal_input/input.xlsx から顧客向け提案書を作る", "proposals/"],
    ], [0.06, 0.24, 0.44, 0.26]))
    A(Spacer(1, 6))
    A(P("モデルの中身は code/model/h3.py に集約されている(読み込み・設計行列・ヘドニック推定・季節効果・Kalman・"
        "ドリフト縮小・TV 計算)。fit.py / predict.py / event_study.py はそれを呼び出して表と図を作る薄い層である。"
        "付録 A に関数ごとの対応表を載せた。"))

    # ===== 2. データ =====
    A(P("2. データ", "h1"))
    A(P("2.1 取り込み(ingest_sheets.py)", "h2"))
    A(KeepTogether(bullets([
        "<b>読む場所</b>: 各ブックの「Mutual Art Raw Data」タブ。Data Sheet ではなく Raw Data を使うのは、"
        "Data Sheet に人間判定 = False の行(対象外ハウス、本人作でない疑い、結果不明・取り下げなど)が混ざっているため。",
        "<b>重複の除外</b>: 【キャンバス】版のブックは【全実績】版と重複するため読まない(Warhol・Hockney・村上)。",
        "<b>整形</b>: 種別を Print / Painting / Work on Paper / Sculpture / Other に統一、日付を ISO 形式に、サイズは"
        "縦・横の大きい方(cm)、制作年は 'ca. 1980' '2019 - 2022' '1960s' などを数値化(範囲は中点、年代は +5)。",
        "<b>作家名</b>: Raw Data の「作家名」列(英語)を使い、sheets_config.json の name_map で表記を揃える。",
    ])))
    A(P(f"2.2 モデルに入る段階での処理(h3.py load_panel, {line_of(h3.load_panel)} 行目)", "h2"))
    A(KeepTogether(bullets([
        "落札(RP &gt; 0)かつ今日以前の日付のみ。不落札は使っていない(→ 8 章の限界)。",
        f"落札 {h3.MIN_LOTS} 件未満の作家は除外。",
        f"サイズ 0 以下・{h3.SIZE_MAX:,.0f}cm 超、エディション {h3.ED_MAX:,} 超は入力ミスとして欠損扱い。"
        "欠損は 0 で埋め、欠損フラグ列を立てる。",
        f"件数の少ないカテゴリは Other にまとめる(Medium {h3.MED_MIN} 件、ハウス {h3.HOUSE_MIN} 件、"
        f"開催国 {h3.PLACE_MIN} 件未満)。",
    ])))
    rows = [["作家", "落札件数", "作品固有の sd(log)", "観測四半期(直近 15 年)", "モデル内の扱い"]]
    for a in hed["n_by_artist"].sort_values(ascending=False).index:
        r = summ.loc[a]
        rows.append([a, f"{int(r.n_sold):,}", f"{r.sigma_eps:.2f}", f"{int(r.n_quarters_window)}",
                     "トレンド分散を他作家の中央値で固定" if r.trend_params_fixed else ""])
    A(table(rows, [0.27, 0.13, 0.17, 0.17, 0.26], align_right=(1, 2, 3)))
    A(P("作品固有の sd は「同じ作家・同じ四半期・同じ属性でも価格がどれだけばらつくか」で、版画が大量にある作家ほど大きい。"
        "この値がそのまま TV 分布の幅になる(6 章)。", "cap"))
    A(PageBreak())

    # ===== 3. モデル① =====
    A(P("3. モデル①: 階層ヘドニック回帰", "h1"))
    A(P("3.1 何を推定しているか", "h2"))
    A(P("落札価格の対数を、「いつ・誰の作品か」と「どんな作品か」に分解する。"))
    A(P("log RP<sub>i</sub> = α<sub>作家, 四半期</sub> + x<sub>i</sub>'(β + b<sub>作家</sub>) + ε<sub>i</sub>　　"
        "ε ~ N(0, σ²<sub>作家</sub>)、b<sub>作家</sub> ~ N(0, τ²)", "eq"))
    A(KeepTogether(bullets([
        "<b>α(作家×四半期)</b>: 基準の作品(Print・Christie's・米国・中央値サイズ)がその四半期にいくらで売れたか。"
        "これが品質調整済み価格指数で、モデル②の入力になる。",
        "<b>β(全作家共通)</b>: Medium・サイズ・エディション・制作年・ハウス・開催国の効果。「こういう作品群はこう高い」という"
        "マクロな傾向。",
        "<b>b(作家ごとのずれ)</b>: 作家ごとに係数がどれだけ違うか。τ が小さい項目ほど全作家共通の値に強く寄る。"
        "データの少ない作家の係数は自動的に共通値に近づき、多い作家(Warhol 2.5 万件)はほぼ独自の値になる。",
        "<b>τ(作家間のばらつき)</b>: 「作家ごとに分けるべきか、全作家共通でよいか」をデータが答えた値。",
    ])))
    A(P("3.2 コードの対応", "h2"))
    A(table([
        ["箇所", "役割"],
        [f"h3.py add_vintage_edition({line_of(h3.add_vintage_edition)} 行目)",
         "制作年 → 売却時の作品年齢 log(1+年齢)、エディション → log(エディション)。欠損は 0 + 欠損フラグ"],
        [f"h3.py Design({line_of(h3.Design)} 行目)",
         "カテゴリの水準と基準サイズを保持し、学習データと予測入力に同じ列を作る。Medium 別のサイズ弾力性もここで作る"],
        [f"Design._drop_collinear({line_of(h3.Design._drop_collinear)} 行目)",
         "作家×四半期の効果を除いた後、他の列の和と完全に一致する列を自動で外す(今回は『開催国 = 韓国』)"],
        [f"h3.py fit_hedonic({line_of(h3.fit_hedonic)} 行目)",
         f"罰則付き加重最小二乗(混合モデルの BLUP と同値)を疎行列で解き、τ と σ を EM 法で {h3.EM_ITER} 回更新"],
    ], [0.36, 0.64]))
    A(P("3.3 結果: 全作家共通の係数(図 1・beta_common.csv)", "h2"))
    lab = [("medium=Painting", "Painting(Print 比)"), ("medium=Sculpture", "Sculpture(Print 比)"),
           ("medium=Work on Paper", "Work on Paper(Print 比)"), ("log_size", "サイズ弾力性(Print)"),
           ("log_size x Painting", "サイズ弾力性の上乗せ(Painting)"), ("log_edition", "エディション数の弾力性"),
           ("log_age", "作品年齢 log(1+年)"), ("house=Sotheby's", "Sotheby's(Christie's 比)"),
           ("house=Phillips", "Phillips"), ("house=SBI Art Auction", "SBI Art Auction"),
           ("house=Mainichi Auction", "毎日オークション"), ("house=Heritage Auctions", "Heritage"),
           ("place=Hong Kong", "香港(米国比)"), ("place=Taiwan", "台湾(米国比)")]
    rows = [["項目", "β(log)", "倍率 e<super>β</super>", "標準誤差", "作家間 τ"]]
    for k, l in lab:
        if k in common.index:
            r = common.loc[k]
            rows.append([l, f"{r.beta:+.2f}", f"{r.multiplier:.2f}", f"{r.se:.2f}", f"{r.tau_between_artist:.2f}"])
    A(table(rows, [0.40, 0.15, 0.15, 0.15, 0.15], align_right=(1, 2, 3, 4)))
    A(Spacer(1, 6))
    A(figure(os.path.join(FIG, "1_beta_common.png"),
             "図 1 全作家共通の係数 β(青点と 95% 区間)と作家間のばらつき ±τ(灰色の帯)。帯が広い項目ほど作家ごとに効果が違う。",
             width=0.85))
    c = common
    sothebys = c.loc["house=Sotheby's", "beta"]
    A(discussion([
        f"<b>Medium が最大の決定要因</b>。同じ作家・同じ時期でも Painting は Print の約 {c.loc['medium=Painting','multiplier']:.0f} 倍、"
        f"Sculpture 約 {c.loc['medium=Sculpture','multiplier']:.1f} 倍。ただし τ が大きく(Painting "
        f"{c.loc['medium=Painting','tau_between_artist']:.2f}、Sculpture {c.loc['medium=Sculpture','tau_between_artist']:.2f})、"
        "倍率は作家によってかなり違う。Medium は作家ごとの係数を使うべき項目。",
        f"<b>サイズ</b>: 版画では長辺 1% 大きいと価格 +{c.loc['log_size','beta']:.2f}%、Painting では約 "
        f"+{c.loc['log_size','beta'] + c.loc['log_size x Painting','beta']:.2f}%。2 乗項が正なので大型ほど伸びが加速する。",
        f"<b>エディション</b>: 10 倍になると約 {1-10**c.loc['log_edition','beta']:.0%} 安い。作家間 τ が "
        f"{c.loc['log_edition','tau_between_artist']:.2f} と小さく、ほぼ全作家共通の法則とみてよい。",
        f"<b>制作年(作品の年齢)</b>: 共通値は弱いが作家差が大きい(τ {c.loc['log_age','tau_between_artist']:.2f})。"
        "作家×四半期の効果を入れているので、これは『同じ時期に売られた古い作品と新しい作品の差』= ヴィンテージ効果である。",
        f"<b>ハウス</b>: Sotheby's は Christie's とほぼ同水準({sothebys:+.2f})、Phillips はやや低め。"
        f"国内では SBI(×{c.loc['house=SBI Art Auction','multiplier']:.2f})・毎日(×{c.loc['house=Mainichi Auction','multiplier']:.2f})。"
        "これは『ハウスが価格を上げる』というより『どの価格帯の作品がどのハウスに出るか』の差も含む点に注意。",
    ]))
    A(PageBreak())

    # ===== 4. モデル② =====
    A(P("4. モデル②: 価格指数・季節効果・ドリフト(成長率)", "h1"))
    A(P("4.1 何を推定しているか", "h2"))
    A(P("モデル①の α(作家×四半期)を時系列として並べ、全作家共通の季節効果を取り除いたうえで、作家ごとに状態空間モデルを当てる。"
        "α には推定誤差の分散があるので、それを観測誤差として Kalman フィルタに渡す(四半期ごとに誤差の大きさが違うことを"
        "正しく扱える)。"))
    A(P("観測: α<sub>t</sub> = μ<sub>t</sub> + s<sub>四半期(t)</sub> + e<sub>t</sub>　　"
        "e<sub>t</sub> ~ N(0, r<sub>t</sub> + σ²<sub>irr</sub>)　(r<sub>t</sub> = α の推定分散)<br/>"
        "表示用(全期間): μ<sub>t</sub> = μ<sub>t-1</sub> + δ<sub>t-1</sub> + η<sub>t</sub>,　"
        "δ<sub>t</sub> = δ<sub>t-1</sub> + ζ<sub>t</sub>　(ローカル線形トレンド)<br/>"
        f"予測用(直近 {h3.DRIFT_WINDOW_Y} 年): μ<sub>t</sub> = μ<sub>t-1</sub> + δ + η<sub>t</sub>　"
        "(ドリフト付きランダムウォーク = ドリフト付きローカルレベル)<br/>"
        "季節: s<sub>Q1</sub> + s<sub>Q2</sub> + s<sub>Q3</sub> + s<sub>Q4</sub> = 0、全作家共通・時間で一定", "eq"))
    A(KeepTogether(bullets([
        "<b>2 本に分けている理由</b>: ドリフトが時間とともに変わる表示用モデルでは、最終時点のドリフトの誤差が大きすぎ、"
        "作家差がまったく出なかった。長期の TV 予測には『直近の平均的な成長率』が適するので、予測用は一定ドリフトにしている。",
        "<b>ドリフトの縮小(経験ベイズ)</b>: 作家単独のドリフトは誤差が大きいので、誤差の大きさに応じて市場平均へ寄せる"
        f"(DerSimonian–Laird)。現在の市場平均は {pct(mk_y)}/年、作家間の真のばらつき τ は {4*tau_q:.3f}(log/年)。",
        f"データが薄い作家(直近 {h3.DRIFT_WINDOW_Y} 年の観測四半期 {h3.MIN_Q_MLE} 未満: "
        f"{'・'.join(summ.index[summ.trend_params_fixed.astype(bool)])})は、トレンドの分散パラメータを他作家の中央値で固定している。",
        "分散パラメータ(σ²<sub>η</sub>, σ²<sub>ζ</sub>, σ²<sub>irr</sub>)は Kalman フィルタの対数尤度を Nelder–Mead で最大化"
        "(初期値 3 通り)。初期状態は拡散的に置き、最初の 2 観測は尤度に入れない。",
    ])))

    A(P("4.2 季節効果(今回追加)", "h2"))
    A(P("α はモデル①でハウス・開催国・作品属性を調整した後の指数だが、四半期ごとの水準差が残っていた。"
        "5 月・11 月のイブニングセールがある Q2・Q4 が高く、夏の Q3 が低い。これは個別作家ではなく市場の暦によるものなので、"
        "<b>全作家共通の 4 つの係数(合計 0)</b>として推定する。作家ごとに推定すると、データの少ない作家ではノイズになる。"))
    A(KeepTogether(bullets([
        "<b>推定方法</b>(h3.py estimate_seasonal): 表示用トレンドの平滑値 μ からの α の乖離を、四半期ごとに精度加重平均"
        "(重み = 1 / (r<sub>t</sub> + σ²<sub>irr</sub>))し、合計 0 に中心化する。季節効果を除いた系列でトレンドを当て直し、"
        f"再び季節効果を推定する、を {h3.SEAS_ITER} 回繰り返す(季節とトレンドの交互推定)。",
        "<b>予測への反映</b>(h3.py forecast_index): 季節調整済みの μ を予測した後、各将来四半期の s を足し戻す。"
        "s の推定誤差の分散も予測分散に加える。",
        "SARIMA を直接当てない理由: 系列の短い作家(数年分)では季節 ARIMA の係数を推定できないこと、"
        "α の推定誤差 r<sub>t</sub> を観測誤差として渡せないこと。長い先の予測の形(直線 + 季節の繰り返し)は"
        "差分つき SARIMA と同じになる。",
    ])))
    rows = [["四半期", "効果(log)", "倍率", "標準誤差", "95% 区間(倍率)"]]
    for q, r in seas.iterrows():
        rows.append([q, f"{r.effect_log:+.3f}", f"{r.multiplier:.3f}", f"{r.se:.3f}",
                     f"{np.exp(r.effect_log-1.96*r.se):.3f} 〜 {np.exp(r.effect_log+1.96*r.se):.3f}"])
    A(table(rows, [0.16, 0.18, 0.16, 0.16, 0.34], align_right=(1, 2, 3)))
    A(Spacer(1, 6))
    A(figure(f_seas, "図 2 四半期の季節効果(seasonal.csv)。年平均の水準に対する倍率 − 1。", width=0.8))
    A(discussion([
        f"Q2 {pct(np.exp(se_[1])-1)}・Q4 {pct(np.exp(se_[3])-1)} に対して Q3 は {pct(np.exp(se_[2])-1)}。"
        f"標準誤差は約 {seas.se.mean():.2f} で、どの四半期も 0 から明確に離れている。",
        "ハウス・開催国はモデル①で調整済みなので、これは『どのハウスで売るか』ではなく『いつ売るか』の差である。"
        "ただし、同じハウスでも Q2・Q4 は目玉セールに良い作品が集まる(イブニング/デイの格の差)ので、"
        "季節効果には『その時期に出る作品の質』も含まれている点に注意。",
        f"Q3 と Q4 の差は約 {1-np.exp(se_[2]-se_[3]):.0%}。売却時期を選べるなら、それだけで TV が 1〜2 割変わる。",
    ]))
    A(P("4.3 コードの対応", "h2"))
    A(table([
        ["箇所", "役割"],
        [f"h3.py kalman_llt({line_of(h3.kalman_llt)} 行目)", "観測誤差が時点ごとに違う Kalman フィルタと平滑化(RTS)。対数尤度も返す"],
        [f"h3.py fit_trend / _fit_group({line_of(h3.fit_trend)}, {line_of(h3._fit_group)} 行目)",
         "分散パラメータを最尤推定。薄い作家は中央値で固定"],
        [f"h3.py _series / estimate_seasonal({line_of(h3._series)}, {line_of(h3.estimate_seasonal)} 行目)",
         "作家ごとの四半期系列を作り季節効果を差し引く / 全作家共通の季節効果を推定"],
        [f"h3.py fit_indices({line_of(h3.fit_indices)} 行目)",
         "季節効果と表示用トレンドを交互に推定し、最後に予測用(直近 DRIFT_WINDOW_Y 年)を当てる"],
        [f"h3.py shrink_drift({line_of(h3.shrink_drift)} 行目)", "予測用ドリフトを作家間で縮小推定"],
        [f"h3.py forecast_index({line_of(h3.forecast_index)} 行目)",
         "縮小後のドリフトで h 四半期先の指数を延ばし、季節効果を足し戻して平均と分散を返す"],
    ], [0.42, 0.58]))
    A(PageBreak())

    # 図 3: 指数
    bands = []
    for a in m["trends"]:
        mu, v = h3.forecast_index(m, a, 20)
        bands.append((np.exp(-1.645 * np.sqrt(v[-1])), np.exp(1.645 * np.sqrt(v[-1]))))
    bands = np.array(bands)
    A(figure(os.path.join(FIG, "2_artist_index.png"),
             "図 3 作家別の品質調整済み価格指数(現在 = 100、対数軸)。横軸は作家ごとに最初のデータの四半期から。"
             "灰色の点と細線は四半期ごとの推定値(季節効果を含む)で、予測部分の灰色の細線は季節効果込みの予測。"
             "青の実線は季節調整済みの平滑値、青の破線と帯は季節調整済みの 5 年予測の中央値と 90% 区間。"))
    A(discussion([
        "2021〜22 年に天井を付けて調整中の作家が多い(ロッカク、松山、小松、塩田、invader、加藤。名和は 2019 年、"
        "Indiana は 2018 年がピーク)。長期で上がり続けているのは Hockney・Katz・草間、村上は 2000 年代から緩やかに下落、"
        "Warhol は 2008 年以降ほぼ横ばい。",
        "予測部分の灰色の細線が四半期ごとにギザギザなのは季節効果を足し戻しているため(TV の計算はこちらを使う)。"
        f"起点は予測起点の四半期({end_q}、季節効果 {pct(np.exp(s_end)-1)})の水準なので、青の破線より少し上(下)から始まる。"
        "90% の帯は季節調整済みの予測を中心に描いている。季節効果(±数 %)は帯の幅に比べて小さく、灰色の細線は帯の中に収まる。",
        "予測の起点は調整後の現在の水準なので、TV は『今の水準から縮小後のドリフトで伸びる』ことを前提にしている。"
        f"直近の下落の勢いはドリフト(直近 {h3.DRIFT_WINDOW_Y} 年の平均)に一部しか反映されない点に注意。",
        f"予測の帯(90%)は 5 年で、作家の中央値でおおむね {np.median(bands[:,0]):.1f}〜{np.median(bands[:,1]):.1f} 倍の幅"
        f"(作家により {bands[:,0].min():.2f}〜{bands[:,1].max():.1f} 倍)。これは指数そのもの(作家全体の相場)の不確実性で、"
        "個別作品のばらつきはこれに上乗せされる。",
    ], "考察(図 3)"))
    A(PageBreak())

    # 図 4: ドリフト
    d = drift_tab.copy()
    top = d.sort_values("growth_raw_y", ascending=False).head(3)
    dist = d[(d.drift_shrunk_q - mk_q).abs() > 1.96 * d.drift_shrunk_se_q]
    A(figure(os.path.join(FIG, "3_drift.png"),
             "図 4 作家別ドリフト。灰色は作家単独の推定(95% 区間)、青は市場平均へ縮小した値(予測に使用)。", width=0.85))
    A(discussion([
        "急騰作家も縮小後は市場平均近くになる: " +
        "、".join(f"{a}(単独 {pct(r.growth_raw_y)}/年 → {pct(r.growth_shrunk_y)})" for a, r in top.iterrows()) +
        "。データの期間が短く誤差が大きいので、過去の急騰をそのまま将来に延ばす根拠がない、というのがモデルの判断である。",
        "縮小後でも市場平均と 95% で区別できるのは " +
        ("、".join(f"{a}({pct(r.growth_shrunk_y)})" for a, r in dist.sort_values("growth_shrunk_y", ascending=False).iterrows())
         if len(dist) else "いない") + "。",
        "結果は推定期間(DRIFT_WINDOW_Y)の選択に敏感。以前の 20 作家データでの試算では、直近 10 年 −2.0%/年、"
        "15 年 +3.8%/年、全期間 +5.8%/年と大きく変わった。TV の水準に直結するので、期間は意図して選ぶ必要がある"
        f"(現在は {h3.DRIFT_WINDOW_Y} 年)。",
        "季節効果を除いたことによるドリフトへの影響は小さい(市場平均は前版 +2.5% → 今回 "
        f"{pct(mk_y)})。季節効果は年平均 0 なので、長期の成長率とはほぼ独立に推定される。",
    ], "考察(図 4)"))
    A(PageBreak())

    # ===== 5→6. モデル③ =====
    A(P("5. モデル③: TV(将来の落札価格)の分布", "h1"))
    A(P(f"5.1 計算式(h3.py value_work, {line_of(h3.value_work)} 行目)", "h2"))
    A(P("log TV<sub>h</sub> ~ N(m, s²)<br/>"
        "m = μ<sub>T+h</sub> + s<sub>四半期(T+h)</sub>(指数の予測、季節込み) + x*'(β + b<sub>作家</sub>)(作品属性)<br/>"
        "s² = Var(μ<sub>T+h</sub>)(相場の不確実性) + Var(s)(季節効果の推定誤差) + Var(x*'β)(係数の推定誤差) + "
        "σ²<sub>作家</sub>(作品固有のばらつき)", "eq"))
    A(KeepTogether(bullets([
        "mean = exp(m + s²/2)、中央値 = exp(m)。s が大きいほど mean は中央値より大きくなる(s = 0.9 で約 1.5 倍、1.3 で約 2.3 倍)。",
        f"割引後純 TV = (1 − 売却コスト {h3.SELL_COST:.0%}) × mean ÷ (1 + {h3.R_DISCOUNT:.0%})<super>h</super>。"
        "売却コストは買い手手数料込みの落札価格に対する率。",
        f"購入価格を入れた場合: その価格と今の公正価値の差(割安・割高)のうち {h3.EPS_PERSIST:.0%} が売却時まで続くと仮定して"
        "分布を条件付ける(EPS_PERSIST)。このとき『購入価格を上回る確率』『平均ベース NPV』『IRR 中央値』も出す。",
        "制作年は評価時点(現在)の作品年齢で固定している(ヴィンテージ効果として扱うため)。",
        f"<b>季節の扱い</b>: TV 表の保有年数 h は 4h 四半期先で計算するので、どの年も予測起点と同じ四半期({end_q} なら Q{q_end})"
        f"に売る前提になり、季節効果 {pct(np.exp(s_end)-1)} が一律に乗る。"
        f"別の四半期に売る場合は倍率 exp(s<sub>売却期</sub> − s<sub>Q{q_end}</sub>) を掛ける(例: Q3 なら ×"
        f"{np.exp(se_[2]-s_end):.2f})。",
    ])))
    A(P(f"5.2 例: 草間彌生 Painting 100cm、Christie's 香港、1995 年制作", "h2"))
    A(P("コマンド: python3 code/model/predict.py --artist \"Yayoi Kusama\" --medium Painting --size-cm 100 "
        "--house \"Christie's\" --place \"Hong Kong\" --creation-year 1995 --horizon 5 --buy-price 500000", "cap"))
    rows = [["保有年数", "mean", "中央値", "5%", "95%", "割引後純 TV(mean)", "購入額を上回る確率", "平均 NPV", "IRR 中央値"]]
    for _, r in tb.iterrows():
        rows.append([f"{int(r.year)}", f"{r['mean']:,.0f}", f"{r['median']:,.0f}", f"{r.p5:,.0f}", f"{r.p95:,.0f}",
                     f"{r.net_mean_disc:,.0f}",
                     "" if pd.isna(r.get("P_beat_cost")) else f"{r.P_beat_cost:.0%}",
                     "" if pd.isna(r.get("NPV_ratio")) else pct(r.NPV_ratio),
                     "" if pd.isna(r.get("IRR_median")) else pct(r.IRR_median)])
    A(table(rows, [0.08, 0.11, 0.11, 0.10, 0.12, 0.13, 0.12, 0.11, 0.12], align_right=tuple(range(9))))
    A(P(f"(購入価格 {buy/1e4:,.0f} 万ドル = 公正価値中央値 {res_g['fair_now_median']/1e4:,.0f} 万ドルの "
        f"{np.exp(res_b['eps0']):.2f} 倍で買えた場合。単位は USD)", "cap"))
    A(figure(f_tv, "図 5 上の例の TV 分布。濃い帯が 25〜75%、薄い帯が 5〜95%、実線が中央値、破線が mean、点線が購入価格。",
             width=0.85))
    g0 = tg.iloc[0]; b_ = tb.iloc[1:]
    A(discussion([
        f"購入価格を入れない場合、この属性の作品の現在の公正価値は中央値 {g0['median']/1e4:,.0f} 万ドル・"
        f"mean {g0['mean']/1e4:,.0f} 万ドル。5〜95% の幅は約 {g0.p5/1e4:,.0f} 万〜{g0.p95/1e4:,.0f} 万ドルで、同じ属性でも "
        f"{g0.p95/g0.p5:.0f} 倍以上の幅がある。現在の説明変数(Medium・サイズ・制作年・ハウス)では、作品の出来・モチーフ・"
        "来歴の差を捉えきれていない。",
        f"{buy/1e4:,.0f} 万ドルで買えた場合、平均ベースの NPV は {pct(b_.NPV_ratio.min(),0)}〜{pct(b_.NPV_ratio.max(),0)} だが、"
        f"割引後に購入額を上回る確率は {b_.P_beat_cost.min():.0%}〜{b_.P_beat_cost.max():.0%}、IRR の中央値は年 "
        f"{pct(b_.IRR_median.min())}〜{pct(b_.IRR_median.max())}。mean は一部の高値に引っ張られて楽観的になり、"
        "確率と IRR は慎重な結果を示す。投資判断ではこれらを並べて見る必要がある。",
        f"成長率({pct(res_g['drift']['growth_shrunk_y'])}/年)が割引率({h3.R_DISCOUNT:.0%})より低いため、"
        "割引後の純 TV は保有年数とともに下がる。現在の仮定の下では、値上がりを待つことよりも『割安に買えるか』が収益の源泉になる。",
        f"前版(公正価値中央値 137 万ドル)より高いのは、主に予測起点 Q{q_end} の季節効果({pct(np.exp(s_end)-1)})が"
        "乗ったため。Q3 に売る前提なら約 "
        f"{res_g['fair_now_median']*np.exp(se_[2]-s_end)/1e4:,.0f} 万ドルになる。",
    ]))
    A(PageBreak())

    # ===== 6. イベントスタディ =====
    A(P("6. 補助分析: ギャラリー所属・美術館収蔵の効果(event_study.py)", "h1"))
    A(P("定性的な作家 Tier・ギャラリー Tier から離れ、『所属・収蔵で価格が変わるか』をデータで検証した。"
        "結果としてモデル本体には入れていない。この分析は年次に集約した指数を使い、年の固定効果を入れているので、"
        "今回の季節効果の追加による影響はない。"))
    A(P("6.1 データと方法", "h2"))
    A(KeepTogether(bullets([
        "<b>出来事のリスト</b>: artist_institutions.csv。Museum Gallery Info の一覧に載る先について、所属開始年・収蔵年を"
        "AtH Collections・キャリア分析・Web 調査で集めた(各行に出典と確度)。オークションデータの期間内に起きた出来事は"
        f"ギャラリー {len(es_g_ev)} 件・美術館 {len(es_m_ev)} 件。",
        "<b>方法(stacked event study)</b>: 出来事ごとに前後 4〜5 年の作家×年の価格指数を切り出し、同じ時期にその種類の出来事が"
        "無い作家を対照として積み上げる。市場全体の動き(年の固定効果)と作家の水準(作家の固定効果)を除いた上で、"
        "出来事からの年数ごとの差を推定。",
        "<b>トレンド調整版</b>: 出来事の前の上昇トレンドを延長し、出来事の後にそこから段差・傾きの変化があるかを推定。",
    ])))
    A(figure(os.path.join(ES, "4_event_study.png"),
             "図 6 単純比較。出来事の 1 年前を 0 とした、対照作家との価格指数の差(log)と 95% 区間。"))
    A(figure(os.path.join(ES, "5_event_study_detrended.png"), "図 7 トレンド調整版。出来事の前のトレンドを延長した線からの差。"))
    names = {"gallery": "ギャラリー所属開始", "museum": "美術館収蔵", "museum_exKusama": "美術館収蔵(草間を除く)"}
    rows = [["イベント", "件数", "出来事前のトレンド", "段差(p 値)", "傾きの変化/年(p 値)"]]
    for k, r in es_sum.iterrows():
        rows.append([names.get(k, k), f"{int(r.n_events)}", f"{pct(r.pre_trend_mean,0)}/年",
                     f"{r.jump:+.2f}({r.jump_p:.2f})", f"{r.slope_change:+.3f}({r.slope_change_p:.2f})"])
    A(table(rows, [0.30, 0.10, 0.20, 0.18, 0.22], align_right=(1, 2, 3, 4)))
    g_post = es_g[es_g.k >= 0].beta.mean(); m_post = es_m[es_m.k >= 0].beta.mean()
    n_kus = int((es_m_ev.artist == "Yayoi Kusama").sum())
    A(discussion([
        f"<b>ギャラリー</b>: 所属の数年前に価格が上がり(図 6 左)、所属後は横ばい(単純比較の事後平均 {g_post:+.2f})。"
        f"トレンド調整版では所属後に延長線を下回る(段差 {es_sum.loc['gallery','jump']:+.2f})。"
        "『ギャラリーが上り調子の作家を獲得している』と読むのが自然で、所属が価格を押し上げる証拠はない。"
        f"真の効果は単純比較({pct(np.exp(g_post)-1,0)})とトレンド調整版({pct(es_sum.loc['gallery','jump'],0)})の間に"
        "あると考えるのが妥当。",
        f"<b>美術館</b>: 単純比較では収蔵後 {pct(np.exp(m_post)-1,0)} だが、出来事をまたいで一定ペースで上がり続けている"
        f"(図 6 右)。トレンドを除くと段差・傾きの変化ともほぼ 0。{len(es_m_ev)} 件中 {n_kus} 件が草間で、"
        f"草間を除くと {int(es_sum.loc['museum_exKusama','n_events'])} 件しか残らない。",
        f"<b>結論</b>: 作家 {n_art} 人・出来事十数件では、ギャラリーごとの格や収蔵効果を推定する精度がない。"
        "モデル本体には入れず、作家・出来事が増えた時点で同じスクリプトを再実行する。",
    ]))
    A(PageBreak())

    # ===== 7. バックテスト =====
    backtest_section(A)

    # ===== 8. 限界 =====
    A(P("8. 現在のモデルの限界と次の課題", "h1"))
    A(table([
        ["限界", "影響", "対応案"],
        ["作品固有のばらつき σ を作家ごとに 1 つで持っている(Print と Painting で共通)",
         "Painting の分布が広すぎ、mean が膨らむ", "σ を作家×Medium 別に推定する"],
        ["Motif・作品の出来・来歴が説明変数に無い", "同属性でも 20 倍の幅が残る", "Motif の収集、画像からのモチーフ判定"],
        ["不落札(RP = 0)を使っていない", "売れた作品だけの価格なので上方に偏る可能性", "落札確率モデル(Heckman 型)との組み合わせ"],
        [f"ドリフトの推定期間({h3.DRIFT_WINDOW_Y} 年)の選択", "TV 水準が大きく変わる", "期間別の感応度表を併記、またはモデル平均"],
        ["<b>季節効果が全作家共通・時間で一定</b>(今回追加)",
         "日本のオークション中心の作家など暦が違う作家、セール構成が変わった時期を表せない",
         "作家グループ(主な販売地域)別の季節効果、時間で動く季節成分(状態に入れる)"],
        ["<b>TV 表は予測起点と同じ四半期に売る前提</b>(今回追加)", f"Q{q_end} の季節効果が一律に乗る",
         "predict.py に売却四半期の引数を追加"],
        [f"売却コストを一律 {h3.SELL_COST:.0%} と仮定", "ハウス・価格帯で実際は 15〜27%", "AH_Info(手数料表)と HP 列から実額で計算"],
        [f"作家数が {n_art} 人", "成長率・ギャラリー効果の作家差がほぼ識別できない", "IGA リストの作家などへ拡大"],
        [f"τ の EM 更新が {h3.EM_ITER} 回の上限で止まっている", "係数への影響は小さいが、厳密な収束ではない", "上限の引き上げ、または REML へ"],
        ["ヴィンテージ効果を評価時点で固定", "保有中の『作品の加齢』による価値変化は入らない", "加齢効果の別推定が必要(現データでは時間効果と分離困難)"],
    ], [0.36, 0.32, 0.32]))
    A(PageBreak())

    # ===== 付録 =====
    A(P("付録 A. ファイルと関数の対応表", "h1"))
    L = line_of
    A(table([
        ["ファイル", "関数(行)", "何をしているか"],
        ["ingest/ingest_sheets.py", "read_raw_local / normalize_raw / parse_creation_year",
         "Raw Data タブを読み、人間判定 = True に絞って整形、制作年を数値化"],
        ["model/h3.py", f"load_panel({L(h3.load_panel)})", "data/clean/ を読み、落札のみ・件数不足作家の除外・欠損処理・カテゴリ集約"],
        ["", f"add_vintage_edition({L(h3.add_vintage_edition)})", "作品年齢とエディション数の変数を作る"],
        ["", f"Design({L(h3.Design)}) / _drop_collinear({L(h3.Design._drop_collinear)})", "設計行列の定義と、完全共線の列の自動除外"],
        ["", f"fit_hedonic({L(h3.fit_hedonic)})", "モデル①: 階層ヘドニックの推定(罰則付き WLS + EM)"],
        ["", f"kalman_llt({L(h3.kalman_llt)}) / fit_trend({L(h3.fit_trend)})", "Kalman フィルタ・平滑化と分散パラメータの最尤推定"],
        ["", f"_series({L(h3._series)}) / estimate_seasonal({L(h3.estimate_seasonal)})", "季節調整済み系列の作成 / 全作家共通の季節効果の推定"],
        ["", f"fit_indices({L(h3.fit_indices)}) / shrink_drift({L(h3.shrink_drift)})", "モデル②: 季節・表示用・予測用トレンドとドリフトの縮小推定"],
        ["", f"fit_all({L(h3.fit_all)})", "①②をまとめて実行し、モデルを 1 つの辞書にまとめる"],
        ["", f"forecast_index({L(h3.forecast_index)}) / value_work({L(h3.value_work)})", "モデル③: 指数の予測(季節込み)と TV 分布・投資指標の計算"],
        ["model/calibrate.py", "buyer_premium / estimate_rho", "買い手手数料率と持続率 ρ をデータから推定"],
        ["model/fit.py", "tables / plot_index / plot_index_artists", "推定結果を tables/ と figures/ に出力"],
        ["model/predict.py", "main / plot_tv", "コマンドラインの入力から TV 表と図を出力"],
        ["analysis/event_study.py", "build_stacks / estimate / estimate_detrended", "単純比較とトレンド調整版のイベントスタディ"],
        ["validation/backtest.py", f"predict_lots({L(backtest.predict_lots)}) / artist_ranking({L(backtest.artist_ranking)}) / "
         f"artist_findings({L(backtest.artist_findings)})", "過去時点までで推定して答え合わせ / 作家別の順位 / 7.3 の考察文の自動生成"],
        ["report/build_report.py", "build", "この PDF を結果フォルダから作る"],
        ["proposal/make_proposal.py", "evaluate / build_pdf", "input.xlsx から提案書(PDF・図・表)を作る"],
        ["paths.py / run_all.py", "new_run / fingerprint / main", "フォルダ構成と日付付き結果フォルダの管理 / 一括実行"],
    ], [0.22, 0.38, 0.40]))
    A(P("付録 B. 主な設定値(h3.py 冒頭)", "h1"))
    A(table([
        ["名前", "値", "意味"],
        ["MIN_LOTS", f"{h3.MIN_LOTS}", "落札がこれ未満の作家はモデルから外す"],
        ["SIZE_MAX / ED_MAX", f"{h3.SIZE_MAX:.0f}cm / {h3.ED_MAX}", "これを超えるサイズ・エディションは入力ミスとして欠損扱い"],
        ["MED_MIN / HOUSE_MIN / PLACE_MIN", f"{h3.MED_MIN} / {h3.HOUSE_MIN} / {h3.PLACE_MIN}", "件数の少ないカテゴリを Other にまとめる閾値"],
        ["BASE", " / ".join(h3.BASE.values()), "係数の基準(β はこれとの比較)"],
        ["MIN_COL_N / TAU2_DEFAULT", f"{h3.MIN_COL_N} / {h3.TAU2_DEFAULT}", "τ 推定に使う作家内の最小件数、推定できない列の τ²"],
        ["MIN_Q_MLE", f"{h3.MIN_Q_MLE}", "観測四半期がこれ未満の作家はトレンド分散を固定"],
        ["DRIFT_WINDOW_Y", f"{h3.DRIFT_WINDOW_Y}", "予測用ドリフトを推定する直近年数(結果への影響が大きい)"],
        ["SEASONAL / SEAS_ITER", f"{h3.SEASONAL} / {h3.SEAS_ITER}", "季節効果を使うか / 季節とトレンドの交互推定の回数(今回追加)"],
        ["SELL_COST / R_DISCOUNT / EPS_PERSIST", f"{h3.SELL_COST} / {h3.R_DISCOUNT} / {h3.EPS_PERSIST}",
         "売却コスト・割引率・割安割高の持続率(predict.py の引数で上書き可)"],
    ], [0.34, 0.22, 0.44]))
    A(P("付録 C. 実行手順", "h1"))
    A(table([
        ["手順", "コマンド"],
        ["1. Excel を置く", "スプレッドシートから「ダウンロード &gt; Microsoft Excel」し、data/raw/&lt;新しいフォルダ名&gt;/ に置く"
         "(名前順で最後のフォルダが使われる。例: 2026Q4)"],
        ["2. 一括実行(約 8 分)", "python3 code/run_all.py(取り込み・推定・検証・この PDF。変更が無ければ何もしない)"],
        ["3. TV 予測", "python3 code/model/predict.py --artist \"Yayoi Kusama\" --medium Painting --size-cm 100 "
         "--house \"Christie's\" --place \"Hong Kong\" --creation-year 1995 --horizon 5 [--buy-price 500000]"],
        ["4. 提案書", "data/proposal_input/input.xlsx に入力して python3 code/proposal/make_proposal.py"],
        ["(補) 設定", "バックテスト: code/validation/backtest_config.json / モデル: code/model/h3.py 冒頭"],
    ], [0.30, 0.70]))
    A(P("付録 D. 前版(2026-10-20)からの変更点", "h1"))
    A(table([
        ["変更", "内容", "結果への影響"],
        ["季節効果の導入", "全作家共通の四半期効果(合計 0)を指数から除いてトレンドを推定し、予測に足し戻す(4.2 節)",
         f"予測線が四半期ごとに上下する。TV は予測起点の四半期(Q{q_end}, {pct(np.exp(s_end)-1)})の水準になる。"
         f"市場平均ドリフトは +2.5% → {pct(mk_y)}"],
        ["図 3(指数)の横軸", "全作家共通の横軸をやめ、作家ごとに最初のデータの四半期から予測の終わりまで表示", "見た目のみ"],
        ["seasonal.csv を追加", "fit.py が季節効果・標準誤差・倍率を出力", "—"],
        ["このレポートの生成スクリプト", "code/report/build_report.py。表・数値は結果フォルダから読む", "推定し直した後に再実行すれば数値が追従"],
    ], [0.22, 0.46, 0.32]))

    PDF = os.path.join(paths.out("report"), f"Art_Pricing_モデル解説_{run_name}.pdf")
    doc = SimpleDocTemplate(PDF, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=16 * mm, title=TITLE, author="Art_Pricing")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"[out] {PDF}")


if __name__ == "__main__":
    build()
