# -*- coding: utf-8 -*-
"""
上昇トレンドの作品群のスクリーニング: 作家ごとに「種別 × サイズ帯 × 制作年代」の作品群を総当たりし、予測の伸びで順位を付ける
==========================================================================================================================
    python3 code/analysis/screening.py --init   # input/作品群スクリーニング_入力.xlsx を作る(既にあれば作らない)
    python3 run_all.py                     # 通常はこちら(解説 PDF の 10 章)
    python3 code/analysis/screening.py          # 単独: results/ の最新フォルダに出力

作品群: 同じ作家で、種別 × サイズ帯(SIZE_BANDS)× 制作年代(10 年ごと)が同じ落札の集まり。
    件数が「最低件数」未満、または直近 3 年の落札が「直近の最低件数」未満の作品群は外す(今買えない・売れない)。
各作品群の予測: 9 章(類似作品)と同じ平滑化・予測(季節調整済みの local linear trend と、直近 15 年の random walk + ドリフト)。
順位の基準 = 悲観シナリオの年率 = 予測ドリフトの片側 (悲観シナリオの水準) 下限。
    伸びが強く誤差が小さいほど高い。伸びがかなり強ければ、誤差が大きめでも上位に残る。
流通量の多い作品群に上昇トレンド(悲観シナリオでもプラス)が無い作家は、件数の条件を「ニッチの…」まで下げて
    上昇トレンド(予測の年率がプラス)の作品群を拾い、「参考(件数少)」として表と図に載せる。
流通量の多い作品群の確認: 種別 / 種別 × サイズ / 種別 × サイズ × 年代の 3 通りの切り方で、落札が
    「流通量の多い作品群の件数」以上の作品群の伸びを出す(screening_major.csv。考察の文章に使う)。
答え合わせ: 予測起点の 5 年前までのデータだけで同じ順位を作り、その後 5 年の実際の伸び(作品群の平均 log 価格の変化)と比べる。
出力: results/<日時>/screening/
"""
import os, sys, re, pickle, argparse
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import h3                                         # noqa: E402
import fit                                        # noqa: E402  (フォント・色の設定)
from fit import C_MUTED, C_GRID, C_TEXT2          # noqa: E402
from comparables import smooth_and_forecast       # noqa: E402

BOOK = os.path.join(paths.INPUT, "作品群スクリーニング_入力.xlsx")
SIZE_BANDS = [0, 30, 60, 100, 150, 10_000]
SIZE_LABELS = ["〜30cm", "30〜60cm", "60〜100cm", "100〜150cm", "150cm〜"]
COLORS = ["#7a3fb0", "#c2185b", "#b8860b"]          # 紫・赤紫・金(9 章の緑・橙・青と重ならない色)
SETTINGS = [("最低件数", 30, "作品群の落札がこれ未満なら外す"),
            ("直近の最低件数", 5, "直近 3 年の落札がこれ未満なら外す(今の流通が少ない)"),
            ("悲観シナリオの水準", 0.8, "順位の基準 = 予測の年率の片側この水準の下限(0.8 = 5 回に 1 回はこれを下回る)"),
            ("表に載せる数", 10, "作家ごと"),
            ("図にする数", 3, "作家ごと(上位から)"),
            ("予測年数", 5, "年"),
            ("答え合わせの年数", 5, "この年数前までのデータで順位を作り、その後の実際の伸びと比べる"),
            ("ニッチの最低件数", 10, "流通量の多い作品群に上昇トレンドが無い作家は、この件数まで下げて上昇トレンドの作品群を拾う"),
            ("ニッチの直近の最低件数", 2, "同じく直近 3 年の落札の件数"),
            ("流通量の多い作品群の件数", 100, "考察で『流通量の多い作品群』とみなす落札件数")]
CUTS = [("種別", ["medium"]), ("種別 × サイズ", ["medium", "size_band"]), ("種別 × サイズ × 年代", ["medium", "size_band", "decade"])]


# ---------------- 入力シート ----------------
def init_book(model, path=BOOK):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.worksheet.datavalidation import DataValidation
    head, note, fill = Font(bold=True), Font(color="6B6A66", size=9), PatternFill("solid", fgColor="F3F2EE")
    wb = Workbook(); ws = wb.active; ws.title = "対象作家"
    for j, (h, d, w) in enumerate([("作成", "○ を付けた行だけ(全行空欄なら全行)", 6), ("作家", "プルダウン", 24)], 1):
        ws.cell(1, j, h).font = head; ws.cell(1, j).fill = fill
        c = ws.cell(2, j, d); c.font = note; c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions["AB"[j - 1]].width = w
    ws.freeze_panes = "A3"
    ws.append(["○", "Yayoi Kusama"]); ws.append(["○", "Takashi Murakami"])
    st = wb.create_sheet("設定")
    for j, (h, w) in enumerate([("項目", 20), ("値", 10), ("説明", 70)], 1):
        st.cell(1, j, h).font = head; st.cell(1, j).fill = fill; st.column_dimensions["ABC"[j - 1]].width = w
    for i, (k, v, d) in enumerate(SETTINGS, 2):
        st.cell(i, 1, k); st.cell(i, 2, v); st.cell(i, 3, d).font = note
    wl = wb.create_sheet("選択肢"); arts = sorted(model["hed"]["artists"])
    for i, a in enumerate(arts, 1):
        wl.cell(i, 1, a)
    dv = DataValidation(type="list", formula1=f"'選択肢'!$A$1:$A${len(arts)}", allow_blank=True, errorStyle="stop")
    ws.add_data_validation(dv); dv.add("B3:B200")
    wb.save(path)


def read_book(path=BOOK):
    st = pd.read_excel(path, sheet_name="設定")
    cfg = {k: v for k, v in zip(st["項目"], st["値"]) if pd.notna(v)}
    s = {k: cfg.get(k, v) for k, v, _ in SETTINGS}
    df = pd.read_excel(path, sheet_name="対象作家", skiprows=[1])
    df = df[df["作家"].notna()]
    if df["作成"].notna().any():
        df = df[df["作成"].astype(str).str.strip().isin(["○", "〇", "o", "O", "1", "TRUE", "True"])]
    return s, list(df["作家"])


# ---------------- スクリーニング ----------------
def groups_of(full, artist):
    d = full[(full["artist"] == artist) & (full["size_missing"] == 0) & full["Creation_year"].notna()].copy()
    d["size_band"] = pd.cut(d["size_cm"], SIZE_BANDS, labels=SIZE_LABELS, right=False).astype(str)
    d["decade"] = (d["Creation_year"] // 10 * 10).astype(int)
    return d


def score_groups(m, d, s, end_q, H):
    """end_q までのデータで各作品群の予測を出す。"""
    z = stats.norm.ppf(float(s["悲観シナリオの水準"]))
    recent_from = (end_q - 12).start_time
    rows = []
    for (med, sb, dec), g in d[d["q"] <= end_q].groupby(["medium", "size_band", "decade"]):
        n_recent = int((g["date"] >= recent_from).sum())
        if len(g) < int(s["最低件数"]) or n_recent < int(s["直近の最低件数"]):
            continue
        sm_ = smooth_and_forecast(m, g, H, end_q=end_q)
        d_, se = sm_["drift_q"], sm_["drift_se_q"]
        rows.append({"medium": med, "size_band": sb, "decade": dec, "n": len(g), "n_recent3y": n_recent,
                     "level_now_usd": float(np.exp(sm_["level"][-1])),
                     "growth_y": float(np.expm1(4 * d_)), "growth_lo95": float(np.expm1(4 * (d_ - 1.96 * se))),
                     "growth_hi95": float(np.expm1(4 * (d_ + 1.96 * se))),
                     "growth_pessimistic": float(np.expm1(4 * (d_ - z * se))),
                     "p_up": float(stats.norm.cdf(d_ / se)) if se > 0 else float(d_ > 0),
                     "level_h_usd": float(np.exp(sm_["mu"][-1])), "_sm": sm_, "_g": g})
    t = pd.DataFrame(rows)
    return t.sort_values("growth_pessimistic", ascending=False).reset_index(drop=True) if len(t) else t


def realized(d, row, origin, end_q, years):
    """作品群の平均 log 価格の、[起点 2 年前, 起点] → [終点 2 年前, 終点] の変化(年率)。"""
    g = d[(d["medium"] == row["medium"]) & (d["size_band"] == row["size_band"]) & (d["decade"] == row["decade"])]
    a = g[(g["q"] > origin - 8) & (g["q"] <= origin)]; b = g[(g["q"] > end_q - 8) & (g["q"] <= end_q)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return float(np.expm1((np.log(b["rp_usd"]).mean() - np.log(a["rp_usd"]).mean()) / years))


def label(r):
    return f"{r['medium']} {r['size_band']}・{int(r['decade'])} 年代"


def major_groups(m, d, s, H):
    """流通量の多い作品群の伸びを 3 通りの切り方で(考察用)。"""
    z = stats.norm.ppf(float(s["悲観シナリオの水準"])); rows = []
    for cut, keys in CUTS:
        for k, g in d.groupby(keys):
            if len(g) < int(s["流通量の多い作品群の件数"]):
                continue
            sm_ = smooth_and_forecast(m, g, H)
            k = k if isinstance(k, tuple) else (k,)
            rows.append({"cut": cut, "group": " ".join(str(v) + ("年代" if key == "decade" else "") for key, v in zip(keys, k)),
                         "medium": k[0], "n": len(g), "growth_y": float(np.expm1(4 * sm_["drift_q"])),
                         "growth_pessimistic": float(np.expm1(4 * (sm_["drift_q"] - z * sm_["drift_se_q"])))})
    return pd.DataFrame(rows)


def plot_top(full, artist, top, H, path, niche=False):
    allw = full[full["artist"] == artist]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.scatter(allw["date"], allw["rp_usd"], s=5, color=C_MUTED, alpha=0.28, lw=0, label=f"{artist} の全落札({len(allw):,} 件)")
    tf_end = None
    for k, (_, r) in enumerate(top.iterrows()):
        c, g, sm_ = COLORS[k], r["_g"], r["_sm"]
        ax.scatter(g["date"], g["rp_usd"], s=13, color=c, alpha=0.75, lw=0,
                   label=f"{k + 1} 位 {label(r)}({len(g)} 件、年率 {r['growth_y']:+.1%}、悲観 {r['growth_pessimistic']:+.1%})")
        ax.plot(sm_["grid"].to_timestamp(), np.exp(sm_["level"]), color=c, lw=2.4)
        tf = pd.period_range(sm_["grid"][-1], periods=4 * H + 1, freq="Q").to_timestamp(); tf_end = tf[-1]
        sd = np.sqrt(sm_["var"])
        ax.fill_between(tf, np.exp(sm_["mu"] - 1.645 * sd), np.exp(sm_["mu"] + 1.645 * sd), color=c, alpha=0.12, lw=0)
        ax.plot(tf, np.exp(sm_["mu"]), color=c, lw=2.4, ls="--")
    ax.plot([], [], color=C_TEXT2, lw=2, label="実線: 平滑線(季節調整済み) / 破線と帯: 予測と 90% 区間")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}" if v < 1e6 else f"${v/1e6:,.1f}M"))
    ax.set_xlim(allw["date"].min(), tf_end)
    lo, hi = allw["rp_usd"].quantile([0.002, 0.998]); ax.set_ylim(lo / 1.5, hi * 1.5)
    ax.set_title(f"{artist}  上昇トレンドの作品群 上位 {len(top)}" + ("(ニッチ・件数少のため参考)" if niche else ""),
                 loc="left", fontsize=11)
    ax.grid(color=C_GRID, lw=0.7); ax.legend(fontsize=7.6, frameon=False, loc="upper left")
    ax.set_ylabel("落札価格(USD、買い手手数料込み)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    a = ap.parse_args()
    m = pickle.load(open(paths.model_path(), "rb"))
    if a.init:
        os.makedirs(paths.INPUT, exist_ok=True)
        if os.path.exists(BOOK):
            raise SystemExit(f"{BOOK} は既にある(上書きしない)。")
        init_book(m); print(f"[init] {BOOK}"); return
    if not os.path.exists(BOOK):
        print(f"[screening] {BOOK} が無いので省略(python3 code/analysis/screening.py --init で作る)"); return
    s, artists = read_book()
    H, years = int(s["予測年数"]), int(s["答え合わせの年数"])
    full = h3.load_panel(verbose=False)
    lv = m["hed"]["design"].levels
    full["medium"] = full["medium"].where(full["medium"].isin(lv["medium"]), "Other")
    out = paths.out("screening")
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    end_q = m["end_q"]; origin = end_q - 4 * years
    tables, checks, majors = [], [], []
    for artist in artists:
        if artist not in m["trends"]:
            print(f"[warn] モデルに無い作家 {artist}"); continue
        d = groups_of(full, artist)
        t = score_groups(m, d, s, end_q, H)
        if t.empty:
            print(f"[screening] {artist}: 条件を満たす作品群が無い"); continue
        t.insert(0, "rank", range(1, len(t) + 1)); t.insert(0, "artist", artist)
        t["niche"] = False
        n_top = int(s["表に載せる数"]); n_fig = int(s["図にする数"])
        name = re.sub(r"[^\w\-]+", "_", artist)
        show = t
        if not (t["growth_pessimistic"] > 0).any():      # 流通量の多い作品群がすべて下降 -> ニッチから上昇を拾う
            s2 = dict(s, **{"最低件数": s["ニッチの最低件数"], "直近の最低件数": s["ニッチの直近の最低件数"]})
            nt = score_groups(m, d, s2, end_q, H)
            if len(nt):
                key = lambda x: list(zip(x["medium"], x["size_band"], x["decade"]))
                nt = nt[[k not in set(key(t)) for k in key(nt)] & (nt["growth_y"] > 0)].reset_index(drop=True)
            if len(nt):
                nt.insert(0, "rank", range(1, len(nt) + 1)); nt.insert(0, "artist", artist); nt["niche"] = True
                show = nt
                print(f"[screening] {artist}: 流通量の多い作品群に上昇トレンドが無いので、ニッチな作品群 {len(nt)} 個から選んだ")
        plot_top(full, artist, show.head(n_fig), H, os.path.join(out, f"top_{name}.png"), niche=bool(show["niche"].iloc[0]))
        tables.append(t.drop(columns=["_sm", "_g"]).assign(listed=(t["rank"] <= n_top) & (show is t)))
        if show is not t:
            tables.append(show.drop(columns=["_sm", "_g"]).assign(listed=lambda x: x["rank"] <= n_top))
        mg = major_groups(m, d, s, H); mg.insert(0, "artist", artist); majors.append(mg)
        # 答え合わせ: 起点の 5 年前までで順位を作り、その後の実際の伸びと比べる
        tb = score_groups(m, d, s, origin, H)
        if len(tb):
            tb["realized_y"] = [realized(d, r, origin, end_q, years) for _, r in tb.iterrows()]
            tb = tb[tb["realized_y"].notna()]
        if len(tb) >= 5:
            rho_ = float(tb["growth_pessimistic"].rank().corr(tb["realized_y"].rank()))
            top3 = tb.head(3)["realized_y"].mean()
            checks.append({"artist": artist, "origin": str(origin), "n_groups": len(tb), "spearman": rho_,
                           "realized_top3": top3, "realized_all_median": tb["realized_y"].median(),
                           "realized_bottom3": tb.tail(3)["realized_y"].mean(),
                           "top3_groups": " / ".join(label(r) for _, r in tb.head(3).iterrows())})
        print(f"[screening] {artist}: 作品群 {len(t)}、1 位 {label(t.iloc[0])} 年率 {t.iloc[0]['growth_y']:+.1%}"
              f"(悲観 {t.iloc[0]['growth_pessimistic']:+.1%})")
    if tables:
        pd.concat(tables).to_csv(os.path.join(out, "screening.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(out, "screening_check.csv"), index=False)
    if majors:
        pd.concat(majors).to_csv(os.path.join(out, "screening_major.csv"), index=False)
    if checks:
        print(pd.DataFrame(checks).round(3).to_string(index=False))
    print(f"[out] {out}/")


if __name__ == "__main__":
    main()
