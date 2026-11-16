# -*- coding: utf-8 -*-
"""
類似作品のトレンド: 入力した作品(作家・種別・サイズ・制作年)に近い作品の売買履歴だけで平滑線と予測線を引く
=====================================================================================================
    python3 code/analysis/comparables.py --init   # input/類似作品_入力.xlsx を作る(既にあれば作らない)
    python3 run_all.py                       # 通常はこちら(入力シートの各行について図を作り、解説 PDF に載せる)
    python3 code/analysis/comparables.py          # 単独: results/ の最新フォルダに出力

入力シート(すべてプルダウン): 作家・種別・サイズ(cm, 最大辺)・制作年。「設定」シートで近さの幅を変えられる。
    比較_種別・比較_サイズ・比較_制作年を入れると、同じ作家の別の条件の類似作品を緑で同じ図に重ねる。
類似作品: 同じ作家・同じ種別で、サイズが ±サイズ許容幅、制作年が ±制作年許容幅 の落札
    (サイズ・制作年が不明の落札は除く)。最低件数に満たなければ、幅を 1.5 倍・2 倍・3 倍と広げる。
平滑線: 類似作品の log 落札価格(USD)を四半期ごとに平均し、全作家共通の季節効果を差し引いて
    local linear trend(Kalman 平滑化)。観測誤差 = 四半期内のばらつき ÷ 件数。
予測線: 直近 DRIFT_WINDOW_Y 年の random walk + 一定ドリフトで延ばす(季節のギザギザは付けない)。
    帯は「類似作品の典型的な価格水準」の 90% 区間で、個々の落札のばらつきはさらに上乗せされる。
    作家全体のモデル(縮小推定)と違い、類似作品だけのデータなので件数が少ないと帯が広い。
青線: 作家全体のモデル(品質調整済み指数の平滑値と予測、季節調整済み)を、類似作品の属性(ハウス・サイズなど)の
    平均で価格に換算したもの。橙(類似作品だけ)と比べると、その価格帯が作家全体より強いか弱いかが分かる。
出力: results/<日時>/comparables/<番号>_<作家>_<種別>_<サイズ>cm_<制作年>.png、comparables.csv
"""
import os, sys, re, pickle, argparse, datetime
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import h3                                         # noqa: E402
import fit                                        # noqa: E402  (フォント・色の設定)
from fit import C_SERIES, C_MUTED, C_GRID, C_TEXT2   # noqa: E402

BOOK = os.path.join(paths.INPUT, "類似作品_入力.xlsx")
S_IN, S_SET, S_LISTS = "入力", "設定", "選択肢"
C_ORANGE, C_GREEN = "#e07b1f", "#1f8a5b"
SIZES = list(range(10, 100, 5)) + list(range(100, 410, 10))
YEARS = list(range(1940, datetime.date.today().year + 1))
SETTINGS = [("サイズの許容幅", 0.3, "±この割合(0.3 = ±30%)のサイズを類似とみなす"),
            ("制作年の許容幅", 5, "±この年数の制作年を類似とみなす"),
            ("最低件数", 20, "これに満たなければ幅を 1.5 倍・2 倍・3 倍と広げる"),
            ("予測年数", 5, "年")]
WIDEN = [1.0, 1.5, 2.0, 3.0]


# ---------------- 入力シート ----------------
COLS = [("作成", "○ を付けた行だけ(全行空欄なら全行)", 6), ("作家", "プルダウン", 22), ("種別", "プルダウン", 14),
        ("サイズ(cm)", "最大辺。プルダウン", 11), ("制作年", "プルダウン", 9),
        ("比較_種別", "緑で重ねる別の条件(任意)。プルダウン", 14), ("比較_サイズ(cm)", "プルダウン", 11),
        ("比較_制作年", "プルダウン", 10), ("メモ", "解説 PDF には出ない", 26)]
EXAMPLES = [["○", "Yayoi Kusama", "Painting", 100, 1995, "Painting", 30, 2010, "記入例"],
            ["○", "Takashi Murakami", "Print", 50, 2010, "Painting", 100, 2005, "記入例"]]


def init_book(model, path=BOOK, rows=None, settings=None):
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
    ws.row_dimensions[2].height = 30
    ws.freeze_panes = "A3"
    for r in (rows if rows is not None else EXAMPLES):
        ws.append(r)
    st = wb.create_sheet(S_SET)
    for j, (h, w) in enumerate([("項目", 18), ("値", 10), ("説明", 60)], 1):
        st.cell(1, j, h).font = head; st.cell(1, j).fill = fill; st.column_dimensions[L(j)].width = w
    for i, (k, v, d) in enumerate(SETTINGS, 2):
        st.cell(i, 1, k); st.cell(i, 2, (settings or {}).get(k, v)); st.cell(i, 3, d).font = note
    lv = model["hed"]["design"].levels
    lists = {"作家": sorted(model["hed"]["artists"]), "種別": lv["medium"], "サイズ": SIZES, "制作年": YEARS}
    wl = wb.create_sheet(S_LISTS); ref = {}
    for j, (k, vals) in enumerate(lists.items(), 1):
        wl.cell(1, j, k).font = head
        for i, v in enumerate(vals, 2):
            wl.cell(i, j, v)
        ref[k] = f"'{S_LISTS}'!${L(j)}${2}:${L(j)}${len(vals) + 1}"
    names = [h for h, _, _ in COLS]
    for col, key in [("作家", "作家"), ("種別", "種別"), ("サイズ(cm)", "サイズ"), ("制作年", "制作年"),
                     ("比較_種別", "種別"), ("比較_サイズ(cm)", "サイズ"), ("比較_制作年", "制作年")]:
        j = names.index(col) + 1
        dv = DataValidation(type="list", formula1=ref[key], allow_blank=True, errorStyle="stop", error="一覧から選んでください")
        ws.add_data_validation(dv); dv.add(f"{L(j)}3:{L(j)}500")
    wb.save(path)


def read_book(path=BOOK):
    st = pd.read_excel(path, sheet_name=S_SET)
    cfg = dict(zip(st["項目"], st["値"]))
    get = lambda k, d: d if pd.isna(cfg.get(k, np.nan)) else cfg[k]
    s = dict(size_tol=float(get("サイズの許容幅", 0.3)), year_tol=float(get("制作年の許容幅", 5)),
             min_n=int(get("最低件数", 20)), horizon=int(get("予測年数", 5)))
    df = pd.read_excel(path, sheet_name=S_IN, skiprows=[1])
    for c in [h for h, _, _ in COLS]:
        if c not in df:
            df[c] = np.nan
    df["_row"] = df.index + 3
    df = df[df["作家"].notna()]
    if df["作成"].notna().any():
        df = df[df["作成"].astype(str).str.strip().isin(["○", "〇", "o", "O", "1", "TRUE", "True"])]
    return s, df


# ---------------- 類似作品と平滑化 ----------------
def pick(full, artist, medium, size, year, s):
    """近い作品を選ぶ。件数が足りなければ幅を広げる。"""
    base = full[(full["artist"] == artist) & (full["medium"] == medium) & (full["size_missing"] == 0)
                & full["Creation_year"].notna()]
    for k in WIDEN:
        st, yt = s["size_tol"] * k, s["year_tol"] * k
        c = base[(np.abs(np.log(base["size_cm"] / size)) <= np.log1p(st)) & ((base["Creation_year"] - year).abs() <= yt)]
        if len(c) >= s["min_n"]:
            break
    return c, st, yt, k


def smooth_and_forecast(m, comp, H, end_q=None):
    """end_q: 平滑化・予測の終点(既定はモデルの予測起点。スクリーニングの答え合わせでは過去の時点)。"""
    end_q = end_q or m["end_q"]; seas = np.asarray(m["seasonal"])
    grid = pd.period_range(comp["q"].min(), end_q, freq="Q")
    g = comp.assign(y=np.log(comp["rp_usd"])).groupby("q")["y"]
    mean, n = g.mean().reindex(grid), g.size().reindex(grid).fillna(0)
    within = (comp.assign(y=np.log(comp["rp_usd"])).groupby("q")["y"].transform(lambda v: v - v.mean()))
    s2 = float((within ** 2).sum() / max(len(comp) - comp["q"].nunique(), 1)) if len(comp) > comp["q"].nunique() else \
        float(np.median(m["hed"]["sigma_a"]) ** 2)
    y = (mean - seas[np.asarray(grid.quarter) - 1]).to_numpy()
    r = np.where(n > 0, s2 / np.maximum(n, 1), 1.0)
    nq = int(np.isfinite(y).sum())
    med = lambda key: np.median([m["trends"][a][key]["params"] for a in m["trends"]], axis=0)
    disp = h3.fit_trend(y, r, slope=True, fixed=None if nq >= h3.MIN_Q_MLE else med("disp"))
    keep = grid >= end_q - 4 * h3.DRIFT_WINDOW_Y
    yw, rw = y[keep], r[keep]
    fc = h3.fit_trend(yw, rw, slope=False, fixed=None if np.isfinite(yw).sum() >= h3.MIN_Q_MLE else med("fc"))
    # 水準の揺れ(sigma^2_eta)が 0 に張り付くと平滑線が一直線になり、ドリフトの誤差が小さく出すぎる
    # (作品の構成の入れ替わりなどの揺れを無視することになる)。作家全体の中央値を下限にする。
    floor = med("fc")
    if fc["params"][0] < floor[0]:
        fc = h3.fit_trend(yw, rw, slope=False, fixed=[floor[0], 0.0, max(fc["params"][2], floor[2])])
    a, P = fc["af"][-1].copy(), fc["Pf"][-1].copy()
    Q = np.diag([fc["params"][0], 0.0])
    mu, var = [a[0]], [P[0, 0]]
    for _ in range(4 * H):
        a = h3._T @ a; P = h3._T @ P @ h3._T.T + Q
        mu.append(a[0]); var.append(P[0, 0])
    mu, var = np.array(mu), np.array(var)
    # 予測の起点を平滑線の終点にそろえる(表示用と予測用でモデルが違うため)
    shift = disp["as"][-1, 0] - mu[0]
    return dict(grid=grid, level=disp["as"][:, 0], mu=mu + shift, var=var, drift_q=fc["af"][-1, 1],
                drift_se_q=np.sqrt(fc["Pf"][-1, 1, 1]), nq=nq, s2=s2, fixed=disp["fixed"])


def model_line(m, artist, comp, H):
    """作家全体のモデルの平滑値と予測(季節調整済み)を、類似作品の属性の平均(x'(beta + b_a) の平均)で価格に換算。"""
    hed, tr = m["hed"], m["trends"][artist]
    d = comp.copy()
    for c in ["medium", "house", "place"]:
        d[c] = d[c].where(d[c].isin(hed["design"].levels[c]), "Other")
    q = float(np.mean(hed["design"].matrix(d) @ hed["beta_a"][artist]))
    mu, v = h3.forecast_index(m, artist, 4 * H)
    tf = pd.period_range(m["end_q"], periods=len(mu), freq="Q")
    mu = mu - np.asarray(m["seasonal"])[np.asarray(tf.quarter) - 1]
    lvl = tr["disp"]["as"][:, 0]
    mu = mu - mu[0] + lvl[-1]                          # 予測の起点を平滑線の終点にそろえる
    return dict(grid=tr["grid"], level=lvl + q, mu=mu + q, var=v, growth_y=float(m["drift"].loc[artist, "growth_shrunk_y"]))


def growth(sm_):
    g = lambda z: float(np.expm1(4 * (sm_["drift_q"] + z * sm_["drift_se_q"])))
    return g(0), g(-1.96), g(1.96)


def draw_group(ax, comp, sm_, H, color, label, s_pt=16):
    ax.scatter(comp["date"], comp["rp_usd"], s=s_pt, color=color, alpha=0.85, lw=0, label=f"{label}({len(comp)} 件)")
    ax.plot(sm_["grid"].to_timestamp(), np.exp(sm_["level"]), color=color, lw=2.4)
    tf = pd.period_range(sm_["grid"][-1], periods=4 * H + 1, freq="Q").to_timestamp()
    sd = np.sqrt(sm_["var"])
    ax.fill_between(tf, np.exp(sm_["mu"] - 1.645 * sd), np.exp(sm_["mu"] + 1.645 * sd), color=color, alpha=0.12, lw=0)
    ax.plot(tf, np.exp(sm_["mu"]), color=color, lw=2.4, ls="--")


def plot(full, artist, groups, ml, H, title, crit, path):
    """groups: [(comp, sm_, 色, ラベル), ...]。ml: 作家全体のモデルの線(青)。"""
    allw = full[full["artist"] == artist]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.scatter(allw["date"], allw["rp_usd"], s=5, color=C_MUTED, alpha=0.3, lw=0, label=f"{artist} の全落札({len(allw):,} 件)")
    for comp, sm_, color, label in groups:
        draw_group(ax, comp, sm_, H, color, label)
    t = ml["grid"].to_timestamp()
    tf = pd.period_range(ml["grid"][-1], periods=len(ml["mu"]), freq="Q").to_timestamp()
    ax.plot(t, np.exp(ml["level"]), color=C_SERIES, lw=2.0, label="作家全体のモデル(類似作品の属性で換算)")
    sd = np.sqrt(ml["var"])
    ax.fill_between(tf, np.exp(ml["mu"] - 1.645 * sd), np.exp(ml["mu"] + 1.645 * sd), color=C_SERIES, alpha=0.10, lw=0)
    ax.plot(tf, np.exp(ml["mu"]), color=C_SERIES, lw=2.0, ls="--")
    ax.plot([], [], color=C_TEXT2, lw=2, label="実線: 平滑線(季節調整済み) / 破線と帯: 予測と 90% 区間")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}" if v < 1e6 else f"${v/1e6:,.1f}M"))
    ax.set_xlim(allw["date"].min(), tf[-1])
    lo, hi = allw["rp_usd"].quantile([0.002, 0.998])
    ax.set_ylim(lo / 1.5, hi * 1.5)
    ax.set_title(title, loc="left", fontsize=11)
    ax.text(0, -0.12, crit, transform=ax.transAxes, fontsize=7.8, color=C_TEXT2, va="top")
    ax.grid(color=C_GRID, lw=0.7); ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.set_ylabel("落札価格(USD、買い手手数料込み)")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def cond(medium, size, year, st, yt, k):
    return (f"{medium}、サイズ {size / (1 + st):.0f}〜{size * (1 + st):.0f}cm、制作年 {year - yt:.0f}〜{year + yt:.0f} 年"
            + (f"(幅を {k:g} 倍に拡大)" if k > 1 else ""))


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
        print(f"[comparables] {BOOK} が無いので省略(python3 code/analysis/comparables.py --init で作る)"); return
    s, rows = read_book()
    full = h3.load_panel(verbose=False)
    lv = m["hed"]["design"].levels
    full["medium"] = full["medium"].where(full["medium"].isin(lv["medium"]), "Other")
    out = paths.out("comparables")
    for f in os.listdir(out):                         # 入力が変わったときに古い図が残らないように
        os.remove(os.path.join(out, f))
    H = s["horizon"]; summ = []
    for i, (_, r) in enumerate(rows.iterrows(), 1):
        artist, medium, size, year = r["作家"], r["種別"], float(r["サイズ(cm)"]), float(r["制作年"])
        if artist not in m["trends"]:
            print(f"[warn] {r['_row']} 行目: モデルに無い作家 {artist}"); continue
        comp, st, yt, k = pick(full, artist, medium, size, year, s)
        if len(comp) < 3:
            print(f"[warn] {r['_row']} 行目: 類似作品が {len(comp)} 件しか無いので省略"); continue
        sm_ = smooth_and_forecast(m, comp, H)
        ml = model_line(m, artist, comp, H)
        g_y, g_lo, g_hi = growth(sm_)
        groups = [(comp, sm_, C_ORANGE, f"類似作品: {medium} {size:g}cm・{year:g} 年")]
        crit = [f"橙 = {cond(medium, size, year, st, yt, k)}。予測の年率 {g_y:+.1%}(95% 区間 {g_lo:+.0%}〜{g_hi:+.0%})"]
        row = {"no": i, "artist": artist, "medium": medium, "size_cm": size, "creation_year": year,
               "size_range": f"{size / (1 + st):.0f}-{size * (1 + st):.0f}", "year_range": f"{year - yt:.0f}-{year + yt:.0f}",
               "widened": k, "n_comps": len(comp), "n_quarters": sm_["nq"],
               "first_sale": comp["date"].min().date(), "last_sale": comp["date"].max().date(),
               "level_now_usd": float(np.exp(sm_["level"][-1])), "growth_y": g_y, "growth_lo": g_lo, "growth_hi": g_hi,
               "level_h_usd": float(np.exp(sm_["mu"][-1])),
               "level_h_lo": float(np.exp(sm_["mu"][-1] - 1.645 * np.sqrt(sm_["var"][-1]))),
               "level_h_hi": float(np.exp(sm_["mu"][-1] + 1.645 * np.sqrt(sm_["var"][-1]))),
               "model_growth_y": ml["growth_y"], "model_level_now_usd": float(np.exp(ml["level"][-1])),
               "fixed_params": sm_["fixed"]}
        if pd.notna(r["比較_種別"]) and pd.notna(r["比較_サイズ(cm)"]) and pd.notna(r["比較_制作年"]):
            m2, s2_, y2 = r["比較_種別"], float(r["比較_サイズ(cm)"]), float(r["比較_制作年"])
            c2, st2, yt2, k2 = pick(full, artist, m2, s2_, y2, s)
            if len(c2) >= 3:
                sm2 = smooth_and_forecast(m, c2, H)
                h_y, h_lo, h_hi = growth(sm2)
                groups.append((c2, sm2, C_GREEN, f"比較: {m2} {s2_:g}cm・{y2:g} 年"))
                crit.append(f"緑 = {cond(m2, s2_, y2, st2, yt2, k2)}。予測の年率 {h_y:+.1%}(95% 区間 {h_lo:+.0%}〜{h_hi:+.0%})")
                row.update({"cmp_medium": m2, "cmp_size_cm": s2_, "cmp_creation_year": y2, "cmp_n": len(c2),
                            "cmp_size_range": f"{s2_ / (1 + st2):.0f}-{s2_ * (1 + st2):.0f}",
                            "cmp_year_range": f"{y2 - yt2:.0f}-{y2 + yt2:.0f}", "cmp_widened": k2,
                            "cmp_level_now_usd": float(np.exp(sm2["level"][-1])), "cmp_growth_y": h_y,
                            "cmp_growth_lo": h_lo, "cmp_growth_hi": h_hi})
            else:
                print(f"[warn] {r['_row']} 行目: 比較の類似作品が {len(c2)} 件しか無いので緑は省略")
        crit.append(f"青 = 作家全体のモデル(縮小推定の年率 {ml['growth_y']:+.1%})")
        title = f"{artist} / {medium} {size:g}cm / {year:g} 年制作 に近い作品の売買履歴"
        name = re.sub(r"[^\w\-]+", "_", f"{i:02d}_{artist}_{medium}_{size:g}cm_{year:g}")
        plot(full, artist, groups, ml, H, title, "\n".join(crit), os.path.join(out, name + ".png"))
        row["figure"] = name + ".png"; summ.append(row)
        print(f"[comparables] {i}: {title}  n={len(comp)}  年率 {g_y:+.1%}(作家全体 {ml['growth_y']:+.1%})"
              + (f" / 比較 n={row['cmp_n']} 年率 {row['cmp_growth_y']:+.1%}" if "cmp_n" in row else ""))
    pd.DataFrame(summ).to_csv(os.path.join(out, "comparables.csv"), index=False)
    print(f"[out] {out}/")


if __name__ == "__main__":
    main()
