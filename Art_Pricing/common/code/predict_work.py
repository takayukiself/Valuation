# -*- coding: utf-8 -*-
"""
作品の予測(手法の比較): 入力シートの作品について、今と 1〜5 年後の価格の範囲を最大 6 通りで並べる
==========================================================================================
    cd Art_Pricing && python3 run_all.py              # 通常はこちら(全手法の後、手法の比較の次に実行)
    python3 common/code/predict_work.py               # 単独: common/results/ の最新フォルダに出力

入力: Art_Pricing/input/作品の予測_入力.xlsx(無ければ記入例入りで作る。全てプルダウン)
    作家・種別・サイズ・制作年・エディション数・ハウス・開催地、エスティメートの下限・上限(任意、USD・ハンマー価格)。
手法(エスティメートの列が空なら 4 通り、入っていれば 6 通り):
    ヘドニック                                   hedonic の最新の model.pkl。value_work(購入価格なし)
    ヘドニック + エスティメート(入力あり)       hedonic_est のモデルで今の水準(入力したエスティメートを使う)、
                                                 伸びとその不確かさは hedonic の作家の相場の予測(エスティメートは今の相場で付くため)
    ヘドニック + エスティメート(入力なし)       hedonic_est の最新の model.pkl に「エスティメート欠損」として入力
    勾配ブースティング                           今の水準 = 勾配ブースティング(5 本の分位点)、
                                                 将来の伸びとその不確かさ = hedonic の作家の相場の予測(組み合わせ型)
    勾配ブースティング + エスティメート(入力あり/なし)  同上。学習はエスティメート込み。入力ありは入れた値、なしは欠損
    勾配ブースティングの範囲は、バックテストで狭すぎたので backtest/gb_calibration.csv の倍率で広げる
    (1 年後までの答え合わせで 50%・90% の的中率がちょうどになる倍率)。
    k 年後の分位点 = 今の中央値 + 相場の伸び g_k ± √(補正後の今の幅² + z² × 相場の予測の分散の増分)
出力: common/results/<日時>/predictions/ に 作品の予測.pdf、predictions.csv、NN_<作家>.png
価格は USD・買い手手数料込みの落札価格。円は設定シートの為替で併記。
"""
import os, sys, pickle, datetime
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                       # noqa: E402
import h3                                          # noqa: E402
import fit                                         # noqa: E402  (フォント・色)
import gb_model                                    # noqa: E402

import est_model                                   # noqa: E402,F401  (hedonic_est の model.pkl を読むのに必要)

BOOK = os.path.join(paths.INPUT, "作品の予測_入力.xlsx")
S_IN, S_SET, S_LISTS = "入力", "設定", "選択肢"
SIZES = list(range(10, 100, 5)) + list(range(100, 410, 10))
YEARS = list(range(1940, datetime.date.today().year + 1))
EDITIONS = [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 80, 90, 100, 120, 150, 200, 250, 300, 350, 500]
SETTINGS = [("予測年数", 5, "年"), ("範囲を詳しく見る年", 3, "表と右の図に出す年(何年後)"),
            ("為替(円/USD)", 150, "円の併記に使う一律のレート"),
            ("エスティメートの上下の幅", 0.3, "入力したエスティメートを中として、上 = ×(1 + 幅)、下 = ×(1 − 幅) でも予測する。0 なら上下は出さない")]
COLS = [("作成", "○ を付けた行だけ(全行空欄なら全行)", 6), ("作家", "プルダウン", 22), ("種別", "プルダウン", 14),
        ("サイズ(cm)", "最大辺。プルダウン", 11), ("制作年", "不明なら空欄。プルダウン", 10),
        ("エディション数", "一点物・不明なら空欄。プルダウン", 12), ("ハウス", "想定する売却先。プルダウン", 18),
        ("開催地", "プルダウン", 14),
        ("エスティメート下限(USD)", "任意。ハンマー価格(手数料抜き)。プルダウン", 13),
        ("エスティメート上限(USD)", "任意。片方だけなら同じ値とみなす", 13),
        ("メモ", "PDF には出ない", 30)]
EST_COLS = ["エスティメート下限(USD)", "エスティメート上限(USD)"]
EST_VALUES = sorted({int(b * 10 ** e) for e in range(2, 8) for b in (1, 1.2, 1.5, 1.8, 2, 2.5, 3, 4, 5, 6, 7, 8)
                     if 500 <= b * 10 ** e <= 30_000_000})
_MEMO = "記入例(エスティメートは Claude が 2022 年以降の類似の落札のエスティメートから仮置き)"
EXAMPLES = [["○", "Yayoi Kusama", "Painting", 100, 1995, None, "Christie's", "Hong Kong", 1_000_000, 1_500_000, _MEMO],
            ["○", "Takashi Murakami", "Print", 60, 2010, 300, "Christie's", "USA", 2_000, 3_000, _MEMO],
            ["○", "David Hockney", "Print", 90, 1990, 50, "Sotheby's", "UK", 12_000, 18_000, _MEMO]]
# (表示名, 中身の短い説明, 色, 手法の比較での名前, エスティメートの入力が要るか, 破線か)
METHODS = [
    ("ヘドニック", "属性 + 作家ごとの相場の流れ", fit.C_SERIES, "ヘドニック", False, False),
    ("勾配ブースティング", "今の水準 = 機械学習、伸び = ヘドニックの相場", "#c98a1b", "勾配ブースティング", False, False),
    ("ヘドニック + エスティメート(入力あり・中)", "今の水準 = 入力したエスティメート込み、伸び = ヘドニックの相場", "#5b3a9e",
     "ヘドニック + エスティメート", True, False),
    ("勾配ブースティング + エスティメート(入力あり・中)", "同上(勾配ブースティング)", "#a8322a",
     "勾配ブースティング + エスティメート", True, False),
    ("ヘドニック + エスティメート(入力なし)", "エスティメート込みで学習、入力は欠損", "#b39ddb",
     "ヘドニック + エスティメート(予測時は無し)", False, True),
    ("勾配ブースティング + エスティメート(入力なし)", "同上(勾配ブースティング)", "#e8a59f",
     "勾配ブースティング + エスティメート(予測時は無し)", False, True),
]
MI = {m[0]: m for m in METHODS}
SCEN = {"上": +1, "中": 0, "下": -1}                 # エスティメートの上中下(幅は設定シート)
for _m in [m for m in METHODS if m[4]]:
    for _k in ("上", "下"):
        _n = _m[0].replace("・中)", f"・{_k})")
        MI[_n] = (_n, f"エスティメートを{_k}にした場合", _m[2], _m[3], True, False)
HE, GE = "ヘドニック + エスティメート(入力あり・{})", "勾配ブースティング + エスティメート(入力あり・{})"
ORDER = ["ヘドニック", "勾配ブースティング"] + [HE.format(k) for k in SCEN] + [GE.format(k) for k in SCEN] + \
        ["ヘドニック + エスティメート(入力なし)", "勾配ブースティング + エスティメート(入力なし)"]
GB_CAL = {"勾配ブースティング": "gb", "勾配ブースティング + エスティメート(入力あり・中)": "gb_est",
          "勾配ブースティング + エスティメート(入力なし)": "gb_est_noest"}
PCTS = [5, 25, 50, 75, 95]


# ---------------- 入力シート ----------------
def init_book(levels, artists, path=BOOK, rows=None, settings=None):
    """rows を渡すとその行で作る(列を増やしたときの作り直し用。Excel で保存したプルダウンは openpyxl で
    読み書きすると消えるので、追記ではなく作り直す)。"""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter as L
    head, note, fill = Font(bold=True), Font(color="6B6A66", size=9), PatternFill("solid", fgColor="F3F2EE")
    wb = Workbook(); ws = wb.active; ws.title = S_IN
    for j, (h, d, w) in enumerate(COLS, 1):
        ws.cell(1, j, h).font = head; ws.cell(1, j).fill = fill
        c = ws.cell(2, j, d); c.font = note; c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[L(j)].width = w
    ws.row_dimensions[2].height = 30; ws.freeze_panes = "A3"
    for r in (rows if rows is not None else EXAMPLES):
        ws.append(r)
    st = wb.create_sheet(S_SET)
    for j, (h, w) in enumerate([("項目", 20), ("値", 10), ("説明", 50)], 1):
        st.cell(1, j, h).font = head; st.cell(1, j).fill = fill; st.column_dimensions[L(j)].width = w
    for i, (k, v, d) in enumerate(SETTINGS, 2):
        st.cell(i, 1, k); st.cell(i, 2, (settings or {}).get(k, v)); st.cell(i, 3, d).font = note
    lists = {"作家": artists, "種別": levels["medium"], "サイズ": SIZES, "制作年": YEARS, "エディション数": EDITIONS,
             "ハウス": levels["house"], "開催地": levels["place"], "エスティメート": EST_VALUES}
    wl = wb.create_sheet(S_LISTS); ref = {}
    for j, (k, vals) in enumerate(lists.items(), 1):
        wl.cell(1, j, k).font = head
        for i, v in enumerate(vals, 2):
            wl.cell(i, j, v)
        ref[k] = f"'{S_LISTS}'!${L(j)}$2:${L(j)}${len(vals) + 1}"
    names = [h for h, _, _ in COLS]
    for col, key in [("作家", "作家"), ("種別", "種別"), ("サイズ(cm)", "サイズ"), ("制作年", "制作年"),
                     ("エディション数", "エディション数"), ("ハウス", "ハウス"), ("開催地", "開催地"),
                     (EST_COLS[0], "エスティメート"), (EST_COLS[1], "エスティメート")]:
        j = names.index(col) + 1
        dv = DataValidation(type="list", formula1=ref[key], allow_blank=True, errorStyle="stop", error="一覧から選んでください")
        ws.add_data_validation(dv); dv.add(f"{L(j)}3:{L(j)}500")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    wb.save(path)


def read_book(path=BOOK):
    st = pd.read_excel(path, sheet_name=S_SET)
    cfg = dict(zip(st["項目"], st["値"]))
    get = lambda k, d: d if pd.isna(cfg.get(k, np.nan)) else cfg[k]
    s = dict(horizon=int(get("予測年数", 5)), focus=int(get("範囲を詳しく見る年", 3)), fx=float(get("為替(円/USD)", 150)),
             band=min(max(float(get("エスティメートの上下の幅", 0.3)), 0.0), 0.9))
    s["focus"] = min(max(s["focus"], 1), s["horizon"])
    df = pd.read_excel(path, sheet_name=S_IN, skiprows=[1])
    for c in [h for h, _, _ in COLS]:
        if c not in df:
            df[c] = np.nan
    df = df[df["作家"].notna()]
    if df["作成"].notna().any():
        df = df[df["作成"].astype(str).str.strip().isin(["○", "〇", "o", "O", "1", "TRUE", "True"])]
    return s, df.reset_index(drop=True)


def ensure_book(levels, artists):
    """入力シートが無ければ記入例入りで作る。古い形(エスティメートの列が無い)なら、行と設定を残して作り直す
    (元のファイルはゴミ箱へ)。記入例と同じ作品の行には記入例のエスティメートを入れる。"""
    if not os.path.exists(BOOK):
        init_book(levels, artists)
        print(f"[predict] 入力シートが無いので記入例入りで作成: {BOOK}")
        return
    head = pd.read_excel(BOOK, sheet_name=S_IN, nrows=0).columns
    st = pd.read_excel(BOOK, sheet_name=S_SET)
    if all(c in head for c in EST_COLS) and all(k in set(st["項目"]) for k, _, _ in SETTINGS):
        return
    old = pd.read_excel(BOOK, sheet_name=S_IN, skiprows=[1])
    ex = {(r[1], r[2], float(r[3])): r for r in EXAMPLES}
    rows = []
    for _, r in old.iterrows():
        if pd.isna(r.get("作家")):
            continue
        e = ex.get((r["作家"], r["種別"], float(r["サイズ(cm)"])))
        vals = [None if pd.isna(r.get(c)) else r.get(c) for c, _, _ in COLS if c not in EST_COLS + ["メモ"]]
        memo = r.get("メモ")
        given = [None if pd.isna(r.get(c, np.nan)) else r.get(c) for c in EST_COLS]
        est_v = given if any(v is not None for v in given) else ([e[8], e[9]] if e else [None, None])
        rows.append(vals + est_v + [e[10] if e and not any(v is not None for v in given) else (None if pd.isna(memo) else memo)])
    trash = os.path.expanduser(f"~/.Trash/作品の予測_入力_旧_{datetime.datetime.now():%Y%m%d_%H%M%S}.xlsx")
    os.rename(BOOK, trash)
    init_book(levels, artists, rows=rows, settings=dict(zip(st["項目"], st["値"])))
    print(f"[predict] 入力シートに新しい列・設定を追加して作り直した(元のファイルはゴミ箱: {os.path.basename(trash)})")


def num(v):
    return None if pd.isna(v) else float(v)


def est_of(w):
    """(下限, 上限) USD。片方だけなら同じ値。無ければ None。"""
    lo, hi = num(w.get(EST_COLS[0])), num(w.get(EST_COLS[1]))
    if lo is None and hi is None:
        return None
    lo, hi = lo or hi, hi or lo
    return (min(lo, hi), max(lo, hi))


# ---------------- 予測 ----------------
def hedonic_table(m, w, H):
    r = h3.value_work(m, w["作家"], w["種別"], w["サイズ(cm)"], w["ハウス"], w["開催地"], H,
                      creation_year=num(w["制作年"]), edition=num(w["エディション数"]))
    t = r["table"].rename(columns={"median": "p50"})
    return t[["year"] + [f"p{p}" for p in PCTS]]


def hedonic_est_table(m_e, m_h, w, H, est):
    """入力したエスティメートを使う hedonic_est。今の水準 = hedonic_est の指数の現在値 + 属性・エスティメートの効果、
    伸びとその不確かさ = hedonic の作家の相場の予測(エスティメートは今の相場で付くので、伸びは相場から借りる)。"""
    hed, a = m_e["hed"], w["作家"]; des = hed["design"]
    house = h3._norm_house(pd.Series([w["ハウス"]]))[0]
    ed = num(w["エディション数"])
    row = pd.DataFrame({"medium": [w["種別"] if w["種別"] in des.levels["medium"] else "Other"],
                        "house": [house if house in des.levels["house"] else "Other"],
                        "place": [w["開催地"] if w["開催地"] in des.levels["place"] else "Other"],
                        "size_cm": [float(w["サイズ(cm)"])], "size_missing": [0.0],
                        "date": [pd.Timestamp(year=m_e["end_q"].year, month=7, day=1)],
                        "Creation_year": [np.nan if num(w["制作年"]) is None else num(w["制作年"])],
                        "Edition": [np.nan if ed is None else ed], "Est_low": [est[0]], "Est_high": [est[1]]})
    h3.add_vintage_edition(row)                       # est_model で差し替え済み(log_est・est_missing も作る)
    x = des.matrix(row)[0]
    q = float(x @ hed["beta_a"][a]); vq = float(x @ hed["cov_a"][a] @ x); s2e = float(hed["sigma_a"][a] ** 2)
    mu_e, v_e = h3.forecast_index(m_e, a, 0)
    mu_h, v_h = h3.forecast_index(m_h, a, 4 * H)
    rows = []
    for k in range(H + 1):
        m = mu_e[0] + q + mu_h[4 * k] - mu_h[0]
        sd = np.sqrt(v_e[0] + vq + s2e + max(v_h[4 * k] - v_h[0], 0.0))
        rows.append({"year": k, **{f"p{p}": np.exp(m + stats.norm.ppf(p / 100) * sd) for p in PCTS}})
    return pd.DataFrame(rows)


def gb_now(bundle, w, est=None):
    """今(学習データの最後の四半期)の 5 本の分位点(log)。est = (下限, 上限) か None(欠損)。"""
    end_q = bundle["end_q"]
    ed = num(w["エディション数"])
    row = pd.DataFrame({"artist": [w["作家"]], "medium": [w["種別"]], "house": [w["ハウス"]], "place": [w["開催地"]],
                        "size_cm": [float(w["サイズ(cm)"])], "size_missing": [0.0],
                        "Creation_year": [num(w["制作年"])],
                        "edition_missing": [0.0 if ed else 1.0], "log_edition": [np.log(ed) if ed else 0.0],
                        "date": [end_q.start_time + pd.Timedelta(days=45)],
                        "Est_low": [est[0] if est else np.nan], "Est_high": [est[1] if est else np.nan]})
    X, _ = gb_model.as_cat(gb_model.features(row)[bundle["cols"]], bundle["cats"])
    return gb_model.predict(bundle["models"], X)[0]


def gb_table(bundle, cal, m_h, w, H, est=None):
    """組み合わせ型: 今の水準と幅は勾配ブースティング(倍率で補正)、伸びと不確かさの増分は hedonic の相場の予測。"""
    q = gb_now(bundle, w, est)
    mid = q[2]
    off = {5: cal["k90"] * (q[0] - mid), 25: cal["k50"] * (q[1] - mid), 75: cal["k50"] * (q[3] - mid), 95: cal["k90"] * (q[4] - mid)}
    mu, v = h3.forecast_index(m_h, w["作家"], 4 * H)
    rows = []
    for k in range(H + 1):
        g, dv = mu[4 * k] - mu[0], max(v[4 * k] - v[0], 0.0)
        r = {"year": k, "p50": np.exp(mid + g)}
        for p, o in off.items():
            z = stats.norm.ppf(p / 100)
            r[f"p{p}"] = np.exp(mid + g + np.sign(z) * np.sqrt(o ** 2 + z ** 2 * dv))
        rows.append(r)
    return pd.DataFrame(rows)[["year"] + [f"p{p}" for p in PCTS]]


def load_all():
    def pk(p):
        if not os.path.exists(p):
            raise SystemExit(f"{p} が無い。先にその手法の run_all.py を実行。")
        return pickle.load(open(p, "rb"))
    m_h = pk(os.path.join(paths.latest_run_of("hedonic") or "", "model", "model.pkl"))
    m_e = pk(os.path.join(paths.latest_run_of("hedonic_est") or "", "model", "model.pkl"))
    run_gb = paths.latest_run_of("gradient_boosting") or ""
    gb = {v: pk(os.path.join(run_gb, "model", f"{v}_quantiles.pkl")) for v in ("gb", "gb_est")}
    cal_p = os.path.join(run_gb, "backtest", "gb_calibration.csv")
    cal = pd.read_csv(cal_p).set_index("variant") if os.path.exists(cal_p) else None
    if cal is None:
        print("[predict] gb_calibration.csv が無いので勾配ブースティングの幅は補正しない(倍率 1)")
        cal = pd.DataFrame({"k50": [1.0] * 3, "k90": [1.0] * 3}, index=["gb", "gb_est", "gb_est_noest"])
    comp_p = os.path.join(paths.out("comparison"), "metrics.csv")
    comp = pd.read_csv(comp_p, index_col=0) if os.path.exists(comp_p) else None
    return m_h, m_e, gb, cal, comp


def predict_work(w, H, m_h, m_e, gb, cal, band=0.3):
    est = est_of(w)
    res = {"ヘドニック": hedonic_table(m_h, w, H),
           "勾配ブースティング": gb_table(gb["gb"], cal.loc["gb"], m_h, w, H)}
    if est:
        for k, sgn in SCEN.items():
            if sgn and band <= 0:
                continue
            f = 1 + sgn * band; e = (est[0] * f, est[1] * f)
            res[HE.format(k)] = hedonic_est_table(m_e, m_h, w, H, e)
            res[GE.format(k)] = gb_table(gb["gb_est"], cal.loc["gb_est"], m_h, w, H, e)
    res["ヘドニック + エスティメート(入力なし)"] = hedonic_table(m_e, w, H)
    res["勾配ブースティング + エスティメート(入力なし)"] = gb_table(gb["gb_est"], cal.loc["gb_est_noest"], m_h, w, H)
    return {n: res[n] for n in ORDER if n in res}


# ---------------- 図・PDF ----------------
def usd(v):
    return f"{v/1e6:,.2f}M" if v >= 1e6 else f"{v/1e3:,.0f}k" if v >= 1e3 else f"{v:,.0f}"


def axis_usd(v, _=None):
    return f"{v/1e6:g}M" if v >= 1e6 else f"{v/1e3:g}k" if v >= 1e3 else f"{v:g}"


def plot_work(res, w, focus, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4 + 0.42 * len(res)), gridspec_kw={"width_ratios": [1.0, 1.15]})
    for n in res:
        t, c, dash = res[n], MI[n][2], MI[n][5]
        side = "上" if n.endswith("・上)") else "下" if n.endswith("・下)") else ""
        if side:                                       # エスティメートの上下: 細い点線
            a1.plot(t["year"], t["p50"], color=c, lw=1.1, ls=":", marker="^" if side == "上" else "v", ms=3.5)
            continue
        a1.plot(t["year"], t["p50"], color=c, lw=2, marker="o", ms=3.5, label=n, ls="--" if dash else "-")
        if not dash:
            a1.fill_between(t["year"], t["p25"], t["p75"], color=c, alpha=0.08, lw=0)
    est = est_of(w)
    if est:
        a1.axhspan(est[0], est[1], color=fit.C_MUTED, alpha=0.25, lw=0)
        a1.text(0, est[1], " 入力したエスティメート(ハンマー)", fontsize=7.5, color=fit.C_TEXT2, va="bottom")
    a1.axvline(focus, color=fit.C_TEXT2, lw=0.8, ls=":")
    a1.set_yscale("log"); a1.yaxis.set_major_formatter(FuncFormatter(axis_usd))
    a1.set_xlabel("何年後"); a1.set_ylabel("USD(落札価格、手数料込み)")
    a1.set_title("① 中央値の推移(帯 = 50% 範囲、▲▼点線 = エスティメート上・下、破線 = 入力なし)", loc="left", fontsize=9)
    a1.grid(color=fit.C_GRID)
    names = list(res)[::-1]
    for i, n in enumerate(names):
        r = res[n].set_index("year").loc[focus]; c = MI[n][2]
        if n.endswith(("・上)", "・下)")):             # エスティメートの上下は細く薄く
            a2.plot([r["p5"], r["p95"]], [i, i], color=c, lw=1.0, alpha=0.6, solid_capstyle="butt")
            a2.plot([r["p25"], r["p75"]], [i, i], color=c, lw=4, alpha=0.3, solid_capstyle="butt")
            a2.plot(r["p50"], i, "^" if n.endswith("・上)") else "v", color=c, ms=6)
            a2.text(r["p95"], i, f"  {usd(r['p5'])}〜{usd(r['p95'])}", va="center", fontsize=7, color=fit.C_TEXT2)
            continue
        a2.plot([r["p5"], r["p95"]], [i, i], color=c, lw=1.6, solid_capstyle="butt")
        a2.plot([r["p25"], r["p75"]], [i, i], color=c, lw=7, alpha=0.55, solid_capstyle="butt")
        if est and i == 0:
            a2.axvspan(est[0], est[1], color=fit.C_MUTED, alpha=0.25, lw=0)
        a2.plot(r["p50"], i, "o", color="white", mec=c, mew=2, ms=7)
        a2.text(r["p95"], i, f"  {usd(r['p5'])}〜{usd(r['p95'])}", va="center", fontsize=7.5, color=fit.C_TEXT2)
    a2.set_yticks(range(len(names))); a2.set_yticklabels([n.replace("(", "\n(") for n in names], fontsize=7.5)
    a2.set_xscale("log"); a2.xaxis.set_major_formatter(FuncFormatter(axis_usd))
    lo = min(res[n].set_index("year").loc[focus, "p5"] for n in names)
    hi = max(res[n].set_index("year").loc[focus, "p95"] for n in names)
    a2.set_xlim(lo / 1.5, hi * 6)
    a2.set_title(f"② {focus} 年後の範囲(細線 90%、太線 50%、○ 中央値)", loc="left", fontsize=10)
    a2.grid(axis="x", color=fit.C_GRID)
    fig.suptitle(title_of(w).replace("$", r"\$"), x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def title_of(w):
    bits = [w["作家"], w["種別"], f"{float(w['サイズ(cm)']):.0f} cm"]
    if num(w["制作年"]):
        bits.append(f"{int(w['制作年'])} 年制作")
    if num(w["エディション数"]):
        bits.append(f"ed. {int(w['エディション数'])}")
    bits.append(f"{w['ハウス']} / {w['開催地']}")
    if est_of(w):
        lo, hi = est_of(w)
        bits.append(f"エスティメート ${usd(lo)}〜${usd(hi)}")
    return " ・ ".join(bits)


def build_pdf(works, s, comp, cal, end_q, path):
    import build_report as br
    from build_report import P, table, figure, discussion, on_page, SimpleDocTemplate, A4, mm, PageBreak
    br.FX_REPORT = s["fx"]; F = s["focus"]
    story = []; A = story.append
    A(P("作品の予測(手法の比較)", "title"))
    A(P(f"作品 {len(works)} 点 ・ データの最後 {end_q} ・ 作成 {pd.Timestamp.today().date()} ・ 円は 1 USD = {s['fx']:.0f} 円", "sub"))
    A(P("同じ作品について、今と 1〜5 年後の価格の範囲を手法ごとに並べた。入力シートにエスティメートを入れた作品は、"
        "<b>エスティメートを入力した場合(入力あり)</b>と<b>入力しない場合(入力なし)</b>の両方を出す。"
        f"入力ありは、入れたエスティメートを中として、上(× {1 + s['band']:.2f})・下(× {1 - s['band']:.2f})でも予測し、"
        "エスティメートの見立ての違いで予測がどれだけ動くかを見る。"
        "「入力あり」は今の水準をエスティメート込みのモデルで出し、その先の伸びはヘドニックの相場の予測を使う"
        "(エスティメートは今の相場で付くため)。価格は USD・買い手手数料込みの落札価格、エスティメートはハンマー価格(手数料抜き)。", "body"))
    rows = [["手法", "中身", "答え合わせの誤差", "偏り", "90% 的中率"]]
    for n, d, _, cn, _, _ in METHODS:
        if comp is not None and cn in comp.index:
            r = comp.loc[cn]
            cov = f"{r['90% 的中率']:.0%}"
            if n in GB_CAL and GB_CAL[n] in cal.index:
                cov += f"(補正前。幅を {cal.loc[GB_CAL[n], 'k90']:.1f} 倍に補正)"
            rows.append([n, d, f"{r['誤差']:.2f}", f"{r['偏り']:+.0%}", cov])
        else:
            rows.append([n, d, "-", "-", "-"])
    A(table(rows, [0.31, 0.29, 0.11, 0.08, 0.21], align_right=(2, 3)))
    A(P("表の k = 千ドル、M = 百万ドル。答え合わせ = 手法の比較(reports/手法の比較.pdf)と同じバックテスト(起点から 1〜5 年後の落札を予測。"
        "「入力あり」は落札ごとの本物のエスティメートを使った結果)。誤差 = log 価格の平均絶対誤差(0.9 なら典型的に約 2.5 倍、"
        "0.45 なら約 1.6 倍ずれる)。偏りがマイナス = 予測が高すぎ。勾配ブースティングの補正前の 90% 範囲は狭すぎたので、"
        "1 年後までの答え合わせで的中率が 90% になる倍率で広げている。", "cap"))
    A(discussion([
        "<b>エスティメートを入れると誤差はほぼ半分</b>になる。ただし答え合わせの数字はオークションハウスの本物のエスティメートを使った場合。"
        "自社で付けた値の場合、典型的なずれが ±35% なら誤差は 0.49 程度、2.7 倍ずれると入れない場合と同じになる(勾配ブースティングでの試算)。",
        "<b>エスティメート込みで学習したモデルに、エスティメートを入れずに使うのは不可</b>(入力なしの 2 つ)。"
        "エスティメートの無い落札(全体の 7%、主に安い版画や小さめのハウス)の水準に引っ張られ、答え合わせでも誤差・偏りが大きい。"
        "参考として残している。",
        "エスティメートが無い作品(在庫など)は、ヘドニックと勾配ブースティングの 2 つを見比べる。"], "どの手法を信じるか"))
    allrows = []
    for i, (w, res) in enumerate(works, 1):
        A(PageBreak())
        A(P(f"{i}. {title_of(w)}", "h1"))
        A(figure(w["_fig"], f"図 {i} 左: 手法ごとの中央値の推移(色は右の図と同じ。灰色の帯 = 入力したエスティメート(中))。"
                 f"右: {F} 年後の範囲(▲ = エスティメート上、▼ = 下)。", width=0.98 if len(res) <= 6 else 0.86))
        rows = [["手法", "今の中央値", f"{F} 年後 5%", "25%", "中央値", "75%", "95%"]]
        for n in res:
            t = res[n].set_index("year"); r0, r = t.loc[0], t.loc[F]
            rows.append([n, f"${usd(r0['p50'])}<br/>{br.yen(r0['p50'])}"] +
                        [f"${usd(r[f'p{p}'])}<br/>{br.yen(r[f'p{p}'])}" for p in PCTS])
            for k, rr in t.iterrows():
                allrows.append({"作品": i, "作家": w["作家"], "手法": n, "年後": k, **{f"p{p}": rr[f"p{p}"] for p in PCTS}})
        A(table(rows, [0.28, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12], align_right=tuple(range(1, 7))))
        at = lambda n, k, c: res[n].set_index("year").loc[k, c]
        main = [n for n in res if not MI[n][5] and not n.endswith(("・上)", "・下)"))]
        items = []
        hi_n = max(main, key=lambda n: at(n, F, "p50")); lo_n = min(main, key=lambda n: at(n, F, "p50"))
        items.append(f"{F} 年後の中央値(入力なしの 2 つを除く)は {usd(at(lo_n, F, 'p50'))}({lo_n})〜 {usd(at(hi_n, F, 'p50'))}({hi_n})、"
                     f"差は {at(hi_n, F, 'p50') / at(lo_n, F, 'p50'):.1f} 倍。")
        est = est_of(w)
        if est:
            mid = np.sqrt(est[0] * est[1])
            he, ge = HE.format("中"), GE.format("中")
            items.append(f"入力したエスティメート ${usd(est[0])}〜${usd(est[1])}(中点 ${usd(mid)}、ハンマー価格)に対し、"
                         f"今の中央値はヘドニック + エスティメートで ${usd(at(he, 0, 'p50'))}(中点の {at(he, 0, 'p50') / mid:.2f} 倍)、"
                         f"勾配ブースティング + エスティメートで ${usd(at(ge, 0, 'p50'))}({at(ge, 0, 'p50') / mid:.2f} 倍)。"
                         "手数料込みの落札価格なので、ふつうはエスティメートの中点より 1〜3 割高く出る。")
            base = at("ヘドニック", 0, "p50")
            r_ = at(he, 0, "p50") / base
            items.append(f"エスティメートを入れない ヘドニック(今 ${usd(base)})と比べると {r_:.2f} 倍。" +
                         ("入力したエスティメートは、作家・サイズ・種別から見た平均的な水準より高い(この作品を平均より良い作品と見ている)。"
                          if r_ > 1.3 else "入力したエスティメートは、作家・サイズ・種別から見た平均的な水準より低い。" if r_ < 1 / 1.3
                          else "入力したエスティメートは、作家・サイズ・種別から見た平均的な水準とほぼ同じ。"))
            w90 = lambda n: at(n, F, "p95") / at(n, F, "p5")
            items.append(f"{F} 年後の 90% 範囲の幅(95% ÷ 5%): ヘドニック {w90('ヘドニック'):.0f} 倍 → 入力あり {w90(he):.0f} 倍、"
                         f"勾配ブースティング {w90('勾配ブースティング'):.0f} 倍 → 入力あり {w90(ge):.0f} 倍。"
                         "エスティメートで作品ごとの当たり外れが減る分、範囲が狭くなる(残る幅の多くは相場そのものの不確かさ)。")
            if HE.format("上") in res:
                f_up, f_dn = 1 + s["band"], 1 - s["band"]
                txt = []
                for nm, key in [("ヘドニック + エスティメート", HE), ("勾配ブースティング + エスティメート", GE)]:
                    u, d_, c_ = at(key.format("上"), F, "p50"), at(key.format("下"), F, "p50"), at(key.format("中"), F, "p50")
                    el = np.log(u / d_) / np.log(f_up / f_dn)
                    txt.append(f"{nm}で ${usd(d_)}(下)〜 ${usd(c_)}(中)〜 ${usd(u)}(上)、エスティメート 1 割の違いが予測の約 {el:.1f} 割に効く")
                items.append(f"エスティメートを上(× {f_up:.2f})・下(× {f_dn:.2f})にすると、{F} 年後の中央値は " + "。".join(txt) + "。"
                             "エスティメートの付け方がそのまま結果を動かすので、上下のどこまでを現実的と見るかが判断のポイント。")
        else:
            items.append("エスティメートの列が空なので、入力ありの比較は省略。")
        items.append("伸び(年率)はどの手法もヘドニックの作家の相場の予測を使うので、ほぼ同じ"
                     f"(ヘドニックで {(at('ヘドニック', F, 'p50') / at('ヘドニック', 0, 'p50')) ** (1 / F) - 1:+.1%})。違いは今の水準と範囲の幅。")
        A(discussion(items, "読み取れること(自動生成)"))
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=16 * mm,
                            title="作品の予測", author="Art_Pricing")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return pd.DataFrame(allrows)


def main():
    if not os.environ.get(paths.ENV):
        print(f"[predict] 結果フォルダ: {paths.run_dir()}(最新の結果フォルダに出力)")
    m_h, m_e, gb, cal, comp = load_all()
    ensure_book(m_h["hed"]["design"].levels, sorted(m_h["hed"]["artists"]))
    s, df = read_book()
    if df.empty:
        print("[predict] 入力シートに作品が無い"); return
    out = paths.out("predictions"); works = []
    for i, w in df.iterrows():
        w = w.to_dict()
        if w["作家"] not in m_h["hed"]["artists"]:
            print(f"[predict] {w['作家']}: モデルに無い作家なので省略"); continue
        res = predict_work(w, s["horizon"], m_h, m_e, gb, cal, s["band"])
        w["_fig"] = os.path.join(out, f"{i + 1:02d}_{w['作家'].replace(' ', '_')}.png")
        plot_work(res, w, s["focus"], w["_fig"])
        works.append((w, res))
        r = {n: res[n].set_index("year").loc[s["focus"]] for n in res}
        print(f"[predict] {title_of(w)}\n" + "\n".join(
            f"    {n:<30} {s['focus']} 年後 中央値 ${x['p50']:>12,.0f}  90% ${x['p5']:>11,.0f} 〜 ${x['p95']:>13,.0f}" for n, x in r.items()))
    tab = build_pdf(works, s, comp, cal, gb["gb"]["end_q"], os.path.join(out, "作品の予測.pdf"))
    tab.to_csv(os.path.join(out, "predictions.csv"), index=False)
    print(f"[out] {out}/ に 作品の予測.pdf、predictions.csv、図")


if __name__ == "__main__":
    main()
