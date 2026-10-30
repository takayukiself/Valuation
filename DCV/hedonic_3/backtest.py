# -*- coding: utf-8 -*-
"""
バックテスト: 過去の時点までのデータで推定し、その後のオークション落札をどれだけ当てられたか
==========================================================================================
    python3 hedonic_3/backtest.py                 # 設定は hedonic_3/backtest_config.json
    python3 hedonic_3/backtest.py --config 別の設定.json

設定(backtest_config.json):
    origins        予測起点(四半期)。各起点の末日までのデータだけでモデルを推定する
    horizon_years  何年先まで答え合わせするか
    min_lots       起点時点で落札がこれ未満の作家は対象外
    artists        "all" または作家名のリスト
    criteria       合格の目安(90% / 50% 範囲の的中率の許容幅、偏りの許容幅)
    repeat_sales   リピートセール検証の手数料と、起点の何年前までの購入を使うか

検証:
    ① 個別作品: 起点の後に売れた各作品を属性から予測し、実際の log 価格と比べる(偏り・誤差)
    ② 範囲の的中率: 実際の価格が予測の 50% / 90% 範囲に入った割合
    ③ 年数別: ①② を 1〜horizon 年で分ける
    ④ 作家の指数: 予測した年率の伸び vs 現在のモデル(全データ)の平滑値で見た実際の伸び
    ⑤ リピートセール: 起点前の購入価格で条件付けて売却価格を予測し、元本確保確率の当たり具合を見る
    ⑥ 素朴な予測との比較: 「成長なし」(起点の水準のまま)と「作家の直近 2 年の中央値」(属性を見ない)

出力: hedonic_3/out/backtest/
    lots.csv / metrics.csv / index.csv / repeat.csv   明細と集計
    backtest.png                                       図(4 枚組)
    backtest_report.pdf                                A4 1 枚のまとめ
"""
import os, sys, json, pickle, argparse, datetime
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h3, calibrate                             # noqa: E402
from fit import OUT, C_SERIES, C_MUTED, C_GRID, C_TEXT2   # noqa: E402  (rcParams もここで設定される)

CONFIG = os.path.join(h3.HERE, "backtest_config.json")
OUT_BT = os.path.join(OUT, "backtest")
Z50, Z90 = stats.norm.ppf(0.75), stats.norm.ppf(0.95)
C_ALT, C_ALT2, C_OK, C_NG = "#c98a1b", "#7a5bbf", "#1f8a5b", "#c0443a"


def qnum(p):
    return p.year * 4 + p.quarter


# ---------------- 予測 ----------------
def align_categories(m, d):
    """起点モデルに無いカテゴリ(後から出てきたハウスなど)は Other にする。"""
    des = m["hed"]["design"]
    d = d.copy()
    for c in ["medium", "house", "place"]:
        d[c] = d[c].where(d[c].isin(des.levels[c]), "Other")
    return d


def attr_effect(m, a, X):
    hed = m["hed"]
    return X @ hed["beta_a"][a], np.einsum("ij,jk,ik->i", X, hed["cov_a"][a], X)


def predict_lots(m, test, H, recent_median):
    """起点の後に売れた作品の log 価格の予測分布(平均 m, sd s)と素朴な予測 2 種。"""
    end_q = m["end_q"]; seas = np.asarray(m["seasonal"])
    d = align_categories(m, test).reset_index(drop=True)
    d["hq"] = d["q"].map(qnum) - qnum(end_q)
    d = d[(d["hq"] >= 1) & (d["hq"] <= 4 * H)].reset_index(drop=True)
    X = m["hed"]["design"].matrix(d)
    qi = np.asarray(pd.period_range(end_q, periods=4 * H + 1, freq="Q").quarter) - 1
    out = []
    for a, g in d.groupby("artist"):
        pos = g.index.to_numpy(); h = g["hq"].to_numpy()
        mu, v = h3.forecast_index(m, a, 4 * H)
        q, vq = attr_effect(m, a, X[pos])
        s2e = float(m["hed"]["sigma_a"][a] ** 2)
        level0 = mu[0] - seas[qi[0]]
        out.append(pd.DataFrame({
            "artist": a, "date": g["date"].to_numpy(), "hq": h, "y": g["y"].to_numpy(),
            "m": mu[h] + q, "s": np.sqrt(v[h] + vq + s2e),
            "flat": level0 + seas[qi[h]] + q,                       # 成長なし(起点の水準 + 季節)
            "naive": recent_median.get(a, np.nan)}))                # 作家の直近 2 年の中央値(属性を見ない)
    r = pd.concat(out, ignore_index=True)
    r["hy"] = np.ceil(r["hq"] / 4).astype(int)
    r["z"] = (r["y"] - r["m"]) / r["s"]
    return r


def index_check(m, m_full, arts, H, origin):
    """予測した年率の伸び vs 全データのモデルの平滑値(季節調整済み)で見た実際の伸び。"""
    rows = []
    mk = 4 * m["market"]["drift_market_q"]
    for a in arts:
        if a not in m_full["trends"]:
            continue
        tr = m_full["trends"][a]; grid = tr["grid"]; lvl = tr["disp"]["as"][:, 0]
        if origin not in grid:
            continue
        i0 = grid.get_loc(origin)
        mu, _ = h3.forecast_index(m, a, 4 * H)
        for h in range(1, H + 1):
            t = origin + 4 * h
            if t not in grid or t > m_full["end_q"]:
                continue
            rows.append({"origin": str(origin), "artist": a, "h": h, "pred": (mu[4 * h] - mu[0]) / h,
                         "real": (lvl[grid.get_loc(t)] - lvl[i0]) / h, "market": mk})
    return rows


def repeat_check(m, full, pairs, arts, H, origin, rc):
    """起点前に買った作品を、購入価格で条件付けて売却価格を予測(value_work と同じ式)。"""
    end = origin.end_time; end_q = m["end_q"]; seas = np.asarray(m["seasonal"])
    p = pairs[(pairs["d1"] <= end) & (pairs["d1"] > end - pd.DateOffset(years=rc["max_years_before_origin"]))
              & (pairs["date"] > end) & (pairs["date"] <= end + pd.DateOffset(years=H))
              & pairs["artist"].isin(arts)]
    if p.empty:
        return pd.DataFrame()
    rho = m["calib"]["rho"] if m.get("calib") and m["calib"].get("rho") is not None else h3.EPS_PERSIST
    att = align_categories(m, full.loc[p.index])
    X = m["hed"]["design"].matrix(att)
    rows = []
    for k, (idx, r) in enumerate(p.iterrows()):
        a = r["artist"]; tr = m["trends"][a]; grid = tr["grid"]
        q1 = pd.Period(r["d1"], freq="Q")
        if q1 not in grid:
            continue
        q, vq = attr_effect(m, a, X[[k]]); q, vq = float(q[0]), float(vq[0])
        s2e = float(m["hed"]["sigma_a"][a] ** 2)
        fair1 = tr["disp"]["as"][grid.get_loc(q1), 0] + seas[q1.quarter - 1] + q
        eps0 = r["e1"] - fair1
        h = qnum(pd.Period(r["date"], freq="Q")) - qnum(end_q)
        mu, v = h3.forecast_index(m, a, 4 * H)
        m2 = mu[h] + q + rho * eps0
        s = np.sqrt(max((v[h] - v[0]) + (1 - rho ** 2) * s2e + (1 - rho) ** 2 * (v[0] + vq), 1e-8))
        thr = r["e1"] + np.log((1 + rc["buy_cost"]) / (1 - rc["sell_cost"]))
        rows.append({"origin": str(origin), "artist": a, "title": r["Title"], "buy_date": r["d1"],
                     "sell_date": r["date"], "y_buy": r["e1"], "y_sell": r["e"], "m": m2, "s": s, "rho": rho,
                     "p_pred": 1 - stats.norm.cdf((thr - m2) / s), "beat": float(r["e"] > thr)})
    out = pd.DataFrame(rows)
    if len(out):
        out["z"] = (out["y_sell"] - out["m"]) / out["s"]
    return out


# ---------------- 集計 ----------------
def summarize(g):
    e = g["y"] - g["m"]
    return pd.Series({
        "n": len(g), "bias": np.exp(e.mean()) - 1, "mae": e.abs().mean(),
        "mae_flat": (g["y"] - g["flat"]).abs().mean(), "mae_naive": (g["y"] - g["naive"]).abs().mean(),
        "cov50": (g["z"].abs() < Z50).mean(), "cov90": (g["z"].abs() < Z90).mean(),
        "r2": 1 - (e ** 2).sum() / ((g["y"] - g["y"].mean()) ** 2).sum()})


def judge(tot, crit):
    lo90, hi90 = crit["coverage90"]; lo50, hi50 = crit["coverage50"]; bmax = crit["bias_abs_max"]
    best_bench = min(tot["mae_flat"], tot["mae_naive"])
    return [
        ("90% 範囲の的中率", f"{tot['cov90']:.1%}", f"{lo90:.0%}〜{hi90:.0%}", lo90 <= tot["cov90"] <= hi90),
        ("50% 範囲の的中率", f"{tot['cov50']:.1%}", f"{lo50:.0%}〜{hi50:.0%}", lo50 <= tot["cov50"] <= hi50),
        ("予測の偏り", f"{tot['bias']:+.1%}", f"±{bmax:.0%} 以内", abs(tot["bias"]) <= bmax),
        ("素朴な予測より誤差が小さい", f"誤差 {tot['mae']:.2f} vs {best_bench:.2f}", "モデル < 素朴な予測",
         tot["mae"] < best_bench),
    ]


# ---------------- 図 ----------------
def plot(met_h, met_oh, lots, rep, cfg, path):
    crit = cfg["criteria"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4))
    hy = met_h.index.to_numpy()

    ax = axs[0, 0]
    ax.axhspan(*crit["coverage90"], color=C_SERIES, alpha=0.08, lw=0)
    ax.axhspan(*crit["coverage50"], color=C_ALT, alpha=0.10, lw=0)
    ax.plot(hy, met_h["cov90"], "o-", color=C_SERIES, lw=2, label="90% 範囲")
    ax.plot(hy, met_h["cov50"], "o-", color=C_ALT, lw=2, label="50% 範囲")
    ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("① 範囲の的中率(帯 = 合格の目安)", loc="left", fontsize=10)

    ax = axs[0, 1]
    b = crit["bias_abs_max"]
    ax.axhspan(-b, b, color=C_GRID, alpha=0.6, lw=0)
    for i, (o, g) in enumerate(met_oh.groupby(level=0)):
        ax.plot(g.index.get_level_values(1), g["bias"], "o-", lw=1.4, color=[C_MUTED, C_ALT2, C_ALT, C_NG][i % 4],
                label=f"起点 {o}")
    ax.plot(hy, met_h["bias"], "o-", color=C_SERIES, lw=2.4, label="全起点")
    ax.axhline(0, color=C_TEXT2, lw=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("② 予測の偏り(実際 ÷ 予測中央値 − 1)", loc="left", fontsize=10)

    ax = axs[1, 0]
    w = 0.26
    ax.bar(hy - w, met_h["mae"], w, color=C_SERIES, label="モデル")
    ax.bar(hy, met_h["mae_flat"], w, color=C_MUTED, label="成長なし")
    ax.bar(hy + w, met_h["mae_naive"], w, color=C_ALT, label="作家の直近中央値")
    ax.set_title("③ 誤差(log の平均絶対誤差、小さいほど良い)", loc="left", fontsize=10)

    ax = axs[1, 1]
    if len(rep) >= 20:
        bins = np.linspace(0, 1, 6)
        rep = rep.assign(bin=pd.cut(rep["p_pred"], bins, include_lowest=True))
        g = rep.groupby("bin", observed=True).agg(p=("p_pred", "mean"), r=("beat", "mean"), n=("beat", "size"))
        ax.plot([0, 1], [0, 1], color=C_MUTED, lw=1, ls="--")
        ax.scatter(g["p"], g["r"], s=np.clip(g["n"] * 4, 20, 400), color=C_SERIES, alpha=0.8, zorder=3)
        for _, r in g.iterrows():
            ax.annotate(f"{int(r.n)}", (r.p, r.r), xytext=(6, -3), textcoords="offset points", fontsize=7,
                        color=C_TEXT2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_xlabel("予測した元本確保確率", fontsize=8); ax.set_ylabel("実際に元本確保できた割合", fontsize=8)
    else:
        ax.text(0.5, 0.5, f"リピートセールが {len(rep)} 組しかない", ha="center", va="center", color=C_TEXT2)
        ax.axis("off")
    ax.set_title("④ リピートセール: 元本確保確率の当たり具合(数字 = 件数)", loc="left", fontsize=10)

    for ax in axs.flat[:3]:
        ax.set_xticks(hy); ax.set_xlabel("予測年数(年後)", fontsize=8)
        ax.grid(color=C_GRID, lw=0.7); ax.legend(fontsize=7.5, frameon=False)
    axs[1, 1].grid(color=C_GRID, lw=0.7)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


# ---------------- PDF ----------------
pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5"))
FONT = "HeiseiKakuGo-W5"
INK, MUTED, RULE, FILL = (colors.HexColor(c) for c in ("#1f1e1c", "#6b6a66", "#d9d8d2", "#f3f2ee"))
GLYPH = str.maketrans({"–": "-", "−": "-", "~": "～"})


def para(t, size=8, color=INK, leading=None):
    return Paragraph(t.translate(GLYPH), ParagraphStyle(f"p{size}", fontName=FONT, fontSize=size,
                                                        leading=leading or size * 1.45, textColor=color,
                                                        wordWrap="CJK"))


def table(rows, widths, size=7.6, head=True):
    t = Table([[para(str(v), size, MUTED if (head and i == 0) else INK) for v in r] for i, r in enumerate(rows)],
              colWidths=widths)
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8 if head else 0.3, INK if head else RULE),
                           ("LINEBELOW", (0, 1), (-1, -1), 0.3, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
                           ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    return t


def draw(c, flow, x, y, w):
    _, h = flow.wrapOn(c, w, 1000); flow.drawOn(c, x, y - h); return y - h


def build_pdf(cfg, tot, met_h, verdicts, idx, rep, lots, fig_path, path):
    W, H = A4; M = 13 * mm; CW = W - 2 * M
    c = canvas.Canvas(path, pagesize=A4); c.setTitle("バックテスト結果"); c.setAuthor("DCV")
    c.setFont(FONT, 15); c.setFillColor(INK)
    c.drawString(M, H - M - 5 * mm, "バックテスト結果: オークション価格の予測精度")
    c.setFont(FONT, 7.5); c.setFillColor(MUTED)
    c.drawRightString(W - M, H - M - 1.5 * mm, f"作成 {datetime.date.today().isoformat()}  /  hedonic_3")
    c.drawString(M, H - M - 10 * mm,
                 f"予測起点 {'・'.join(cfg['origins'])}(各起点までのデータだけで推定) / 1〜{cfg['horizon_years']} 年後の落札 "
                 f"{int(tot['n']):,} 件を予測 / 対象: 起点時点で落札 {cfg['min_lots']} 件以上の作家")
    c.setStrokeColor(INK); c.setLineWidth(0.8); c.line(M, H - M - 12 * mm, W - M, H - M - 12 * mm)
    y = H - M - 15 * mm

    # 判定
    n_ok = sum(v[3] for v in verdicts)
    overall = "合格" if n_ok == len(verdicts) else f"{len(verdicts)} 項目中 {n_ok} 項目が合格"
    col = colors.HexColor(C_OK if n_ok == len(verdicts) else ("#c98a1b" if n_ok >= len(verdicts) - 1 else C_NG))
    BW, BH = 34 * mm, 26 * mm
    c.setFillColor(col); c.roundRect(M, y - BH, BW, BH, 2 * mm, fill=1, stroke=0)
    c.setFillColor(colors.white); c.setFont(FONT, 8); c.drawCentredString(M + BW / 2, y - 8 * mm, "総合判定")
    c.setFont(FONT, 12 if len(overall) <= 4 else 8.5)
    c.drawCentredString(M + BW / 2, y - 16 * mm, overall)
    rows = [["項目", "結果", "合格の目安", "判定"]] + [[k, v, g, "合格" if ok else "不合格"] for k, v, g, ok in verdicts]
    t = table(rows, [48 * mm, 40 * mm, 40 * mm, 16 * mm], size=8)
    for i, v in enumerate(verdicts, 1):
        t.setStyle(TableStyle([("TEXTCOLOR", (3, i), (3, i), colors.HexColor(C_OK if v[3] else C_NG))]))
    yt = draw(c, t, M + BW + 4 * mm, y, CW - BW - 4 * mm)
    y = min(y - BH, yt) - 4 * mm

    # 図
    ir = ImageReader(fig_path); iw, ih = ir.getSize(); fh = CW * ih / iw
    c.drawImage(ir, M, y - fh, CW, fh); y -= fh + 3 * mm

    # 年数別の表
    rows = [["予測年数", "件数", "偏り", "誤差(log)", "誤差の目安", "50% 的中", "90% 的中", "成長なしの誤差", "直近中央値の誤差", "R²(学習外)"]]
    for h, r in met_h.iterrows():
        rows.append([f"{h} 年後", f"{int(r.n):,}", f"{r.bias:+.1%}", f"{r.mae:.2f}", f"×÷{np.exp(r.mae):.2f}",
                     f"{r.cov50:.0%}", f"{r.cov90:.0%}", f"{r.mae_flat:.2f}", f"{r.mae_naive:.2f}", f"{r.r2:.2f}"])
    rows.append(["全体", f"{int(tot.n):,}", f"{tot.bias:+.1%}", f"{tot.mae:.2f}", f"×÷{np.exp(tot.mae):.2f}",
                 f"{tot.cov50:.0%}", f"{tot.cov90:.0%}", f"{tot.mae_flat:.2f}", f"{tot.mae_naive:.2f}", f"{tot.r2:.2f}"])
    y = draw(c, table(rows, [CW / 10] * 10, size=7.2), M, y, CW) - 3 * mm

    # 考察(数値から自動で書く)
    ix = pd.DataFrame(idx)
    notes = []
    if len(ix):
        e_m = (ix["pred"] - ix["real"]).abs().mean(); e_mk = (ix["market"] - ix["real"]).abs().mean()
        e_0 = ix["real"].abs().mean()
        notes.append(f"<b>作家の指数の伸び</b>({len(ix)} 件 = 作家 × 起点 × 年数): 年率の誤差はモデル {e_m:.3f}、"
                     f"市場平均を一律に当てた場合 {e_mk:.3f}、伸び 0 とした場合 {e_0:.3f}(log/年)。"
                     + ("作家ごとのドリフトは市場平均より当たっている。" if e_m < e_mk else
                        "作家ごとのドリフトは市場平均を一律に当てるのと同程度かそれ以下で、作家差はほぼ予測できていない。"))
    if len(rep) >= 20:
        brier = ((rep["p_pred"] - rep["beat"]) ** 2).mean(); base = rep["beat"].mean()
        notes.append(f"<b>リピートセール</b>({len(rep)} 組、購入価格で条件付け): 90% 範囲の的中 {(rep['z'].abs() < Z90).mean():.0%}、"
                     f"元本確保確率の予測平均 {rep['p_pred'].mean():.0%} に対し実際は {base:.0%}(Brier {brier:.3f}、"
                     f"一律 {base:.0%} とした場合 {base*(1-base):.3f})。")
    notes.append(f"<b>誤差の目安</b> ×÷{np.exp(tot.mae):.2f} は、予測中央値に対して実際の価格が典型的にこの倍率だけ上下するという意味。"
                 "個別作品の価格は幅が大きいため、提案書では中央値だけでなく範囲と確率で示す必要がある。")
    notes.append("<b>この検証の限界</b>: オークション価格のみ(相対取引・不落札は対象外)。モデルの設定(推定期間 15 年など)は"
                 "全データを見て決めたため、結果はやや甘めに出る可能性がある。古い起点では対象作家が少ない。")
    y = draw(c, para("<br/>".join("・" + n for n in notes), 7.6, leading=11.2), M, y, CW)

    c.setStrokeColor(RULE); c.setLineWidth(0.4); c.line(M, 10 * mm, W - M, 10 * mm)
    c.setFont(FONT, 6.5); c.setFillColor(MUTED)
    c.drawString(M, 6.5 * mm, "設定: hedonic_3/backtest_config.json / 明細: hedonic_3/out/backtest/*.csv / 再実行: python3 hedonic_3/backtest.py")
    c.showPage(); c.save()
    return y


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description="hedonic_3 のバックテスト")
    ap.add_argument("--config", default=CONFIG)
    cfg = json.load(open(ap.parse_args().config, encoding="utf-8"))
    H = int(cfg["horizon_years"])
    h3.MIN_LOTS = int(cfg["min_lots"])
    os.makedirs(OUT_BT, exist_ok=True)

    full = h3.load_panel(verbose=False)
    model_path = os.path.join(OUT, "model.pkl")
    if not os.path.exists(model_path):
        raise SystemExit("hedonic_3/out/model.pkl が無い。先に python3 hedonic_3/fit.py(指数の答え合わせに使う)。")
    m_full = pickle.load(open(model_path, "rb"))
    pairs = calibrate.repeat_pairs(full, full["y"].to_numpy())     # e1 = 購入時の log 価格, e = 売却時

    lots, idx, reps = [], [], []
    for o in cfg["origins"]:
        origin = pd.Period(o, freq="Q"); end = origin.end_time
        print(f"[backtest] 起点 {origin}: {end.date()} までのデータで推定中 …", flush=True)
        m = h3.fit_all(verbose=False, until=end)
        arts = m["hed"]["artists"] if cfg["artists"] == "all" else [a for a in m["hed"]["artists"] if a in cfg["artists"]]
        test = full[(full["date"] > end) & (full["date"] <= end + pd.DateOffset(years=H)) & full["artist"].isin(arts)]
        hist = full[(full["date"] <= end) & (full["date"] > end - pd.DateOffset(years=2))]
        r = predict_lots(m, test, H, hist.groupby("artist")["y"].median().to_dict())
        r.insert(0, "origin", str(origin)); lots.append(r)
        idx += index_check(m, m_full, arts, H, origin)
        reps.append(repeat_check(m, full, pairs, arts, H, origin, cfg["repeat_sales"]))
        print(f"           作家 {len(arts)} 人、答え合わせ {len(r):,} 件、リピートセール {len(reps[-1])} 組")

    lots = pd.concat(lots, ignore_index=True)
    rep = pd.concat([x for x in reps if len(x)], ignore_index=True) if any(len(x) for x in reps) else pd.DataFrame()
    met_h = lots.groupby("hy").apply(summarize)
    met_oh = lots.groupby(["origin", "hy"]).apply(summarize)
    tot = summarize(lots)
    verdicts = judge(tot, cfg["criteria"])

    lots.to_csv(os.path.join(OUT_BT, "lots.csv"), index=False)
    pd.concat({"全起点": met_h}, names=["origin"]).pipe(lambda x: pd.concat([x, met_oh])).to_csv(
        os.path.join(OUT_BT, "metrics.csv"))
    pd.DataFrame(idx).to_csv(os.path.join(OUT_BT, "index.csv"), index=False)
    rep.to_csv(os.path.join(OUT_BT, "repeat.csv"), index=False)
    fig_path = os.path.join(OUT_BT, "backtest.png")
    plot(met_h, met_oh, lots, rep, cfg, fig_path)
    bottom = build_pdf(cfg, tot, met_h, verdicts, idx, rep, lots, fig_path, os.path.join(OUT_BT, "backtest_report.pdf"))
    if bottom < 11 * mm:
        print("[warn] PDF の本文がフッターに重なっている可能性がある")

    print("\n[判定]")
    for k, v, g, ok in verdicts:
        print(f"  {'合格  ' if ok else '不合格'} {k}: {v}(目安 {g})")
    with pd.option_context("display.width", 160):
        print("\n" + met_h.round(3).to_string())
    print(f"\n[out] {OUT_BT}/ に backtest_report.pdf, backtest.png, lots / metrics / index / repeat.csv")


if __name__ == "__main__":
    main()
