# -*- coding: utf-8 -*-
"""
イベントスタディ: ギャラリー所属開始・美術館収蔵の前後で、品質調整済み価格指数がどう動くか
=========================================================================================
    python3 run_all.py                  # 通常はこちら(推定の後に実行される)
    python3 code/analysis/event_study.py     # 単独: results/ の最新フォルダのモデルを使う

入力:
  results/<日時>/model/model.pkl          … 作家×四半期の品質調整済み指数 alpha とその推定分散
  data/reference/artist_institutions.csv … 作家×(ギャラリー/美術館)×開始年(Museum Gallery Info の一覧に載る先のみ)

方法: stacked event study
  1. alpha を作家×年に集約(精度加重平均)= 年次の品質調整済み指数 y_{a,t}
  2. イベント e(作家 a, 開始年 E)ごとに [E-PRE, E+POST] を切り出し、
     その窓で同種イベントの無い作家を対照として積む(処置の重なりによるバイアスを避ける)
  3. y_{s,a,t} = mu_{s,a} + lambda_{s,t} + sum_k beta_k 1[a=処置, t-E=k] + eps    (k=-1 を基準)
     mu: 積み×作家の固定効果(作家の水準), lambda: 積み×年の固定効果(市場全体の動き)
     重み = 1/(Var(y) + 中央値 Var) … 推定誤差の小さい作家ほど重いが極端にならないよう床を置く
     SE は作家クラスタ(クラスタ数が少ないので目安)
  beta_k = イベントから k 年後の、対照作家と比べた価格指数の差(log)。
  k<-1 の beta が 0 から離れていれば「イベント前から既に上がっていた」(逆因果・選抜)のサイン。
"""
import os, sys, pickle
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "common", "code"))
import paths                                      # noqa: E402
import h3                                         # noqa: E402
from fit import C_SERIES, C_MUTED, C_GRID, C_TEXT2   # noqa: E402

EVENTS_CSV = os.path.join(paths.REF, "artist_institutions.csv")
PRE, POST = 4, 5              # 窓(年)
MIN_LOTS_YEAR = 3             # 年次指数に使う最小落札数(作家×年)


def annual_index(model):
    """alpha(作家×四半期)を作家×年に精度加重で集約。"""
    a = model["hed"]["alpha"]; v = model["hed"]["alpha_var"]
    df = pd.DataFrame({"artist": a.index.get_level_values(0), "q": a.index.get_level_values(1),
                       "alpha": a.to_numpy(), "var": v.to_numpy()})
    df["year"] = df["q"].map(lambda p: p.year)
    df["w"] = 1 / df["var"]
    g = df.groupby(["artist", "year"])
    out = pd.DataFrame({"y": g.apply(lambda x: np.sum(x.w * x.alpha) / np.sum(x.w)),
                        "var": 1 / g["w"].sum()}).reset_index()
    lots = (model["hed"]["n_lots_aq"].groupby(level=[0, 1]).sum()
            if "n_lots_aq" in model["hed"] else None)
    return out


def lots_per_year(data_dir=h3.DATA_DIR):
    df = h3.load_panel(data_dir, verbose=False)
    return df.groupby(["artist", df["date"].dt.year]).size().rename("n").reset_index().rename(
        columns={"date": "year"})


def build_stacks(panel, events, kind):
    ev = events[(events["type"] == kind) & events["start_year"].notna()].copy()
    ev["start_year"] = ev["start_year"].astype(int)
    arts = set(panel["artist"])
    stacks, used = [], []
    for i, e in enumerate(ev.itertuples()):
        if e.artist not in arts:
            continue
        E = e.start_year
        win = panel[(panel["year"] >= E - PRE) & (panel["year"] <= E + POST)]
        tr = win[win["artist"] == e.artist]
        k = tr["year"] - E
        if not ((k < 0).any() and (k >= 0).any()):          # 前後に観測が無いイベントは使えない
            continue
        # 対照: 窓内に同種イベントが無い作家
        busy = set(ev[(ev["start_year"] >= E - PRE) & (ev["start_year"] <= E + POST)]["artist"])
        ctrl = win[~win["artist"].isin(busy)]
        s = pd.concat([tr.assign(treated=1), ctrl.assign(treated=0)])
        s["stack"] = i
        s["k"] = np.where(s["treated"] == 1, s["year"] - E, np.nan)
        stacks.append(s)
        used.append({"artist": e.artist, "institution": e.institution, "year": E,
                     "pre_years": int((k < 0).sum()), "post_years": int((k >= 0).sum()),
                     "n_controls": ctrl["artist"].nunique()})
    if not stacks:
        return None, pd.DataFrame(used)
    return pd.concat(stacks, ignore_index=True), pd.DataFrame(used)


def estimate(st):
    ks = [k for k in range(-PRE, POST + 1) if k != -1]
    X = pd.DataFrame({f"k{k}": (st["k"] == k).astype(float) for k in ks})
    fe_a = pd.get_dummies(st["stack"].astype(str) + "|" + st["artist"], drop_first=True, dtype=float)
    fe_t = pd.get_dummies(st["stack"].astype(str) + "|" + st["year"].astype(str), drop_first=True, dtype=float)
    Z = pd.concat([X, fe_a, fe_t], axis=1)
    Z = sm.add_constant(Z.loc[:, Z.std() > 0])
    w = 1 / (st["var"] + st["var"].median())
    groups = pd.factorize(st["artist"])[0]
    res = sm.WLS(st["y"].to_numpy(), Z.to_numpy(), weights=w.to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    names = list(Z.columns)
    G = len(np.unique(groups))
    tcrit = stats.t.ppf(0.975, G - 1)                         # クラスタ数が少ないので t(G-1)
    rows = []
    for k in range(-PRE, POST + 1):
        if k == -1:
            rows.append({"k": k, "beta": 0.0, "se": 0.0, "n_events": int(((st["k"] == k)).sum())})
            continue
        c = f"k{k}"
        if c not in names:
            continue
        j = names.index(c)
        rows.append({"k": k, "beta": res.params[j], "se": res.bse[j],
                     "n_events": int((st["k"] == k).sum())})
    tab = pd.DataFrame(rows)
    tab["lo"] = tab["beta"] - tcrit * tab["se"]; tab["hi"] = tab["beta"] + tcrit * tab["se"]
    tab["pct"] = np.exp(tab["beta"]) - 1

    # 事前トレンド検定(k=-PRE..-2 が全て 0)と、事後平均(k=0..POST)
    def wald(cols, avg=False):
        idx = [names.index(c) for c in cols if c in names]
        if not idx:
            return np.nan, np.nan, np.nan
        R = np.zeros((1 if avg else len(idx), len(names)))
        if avg:
            R[0, idx] = 1 / len(idx)
        else:
            for r, j in enumerate(idx):
                R[r, j] = 1
        b = R @ res.params; V = R @ res.cov_params() @ R.T
        if avg:
            return float(b[0]), float(np.sqrt(V[0, 0])), float(2 * stats.t.sf(abs(b[0] / np.sqrt(V[0, 0])), G - 1))
        F = float(b @ np.linalg.solve(V, b)) / len(idx)
        return F, np.nan, float(stats.f.sf(F, len(idx), G - 1))
    pre = wald([f"k{k}" for k in range(-PRE, -1)])
    post = wald([f"k{k}" for k in range(0, POST + 1)], avg=True)
    return tab, {"pretrend_F": pre[0], "pretrend_p": pre[2], "post_avg": post[0],
                 "post_avg_se": post[1], "post_avg_p": post[2], "clusters": G, "n_obs": len(st)}


# ============================================================
#  トレンド調整版: 処置作家の「イベント前の直線トレンド」を差し引く
# ============================================================
MIN_PRE_DETREND = 3           # 事前トレンドを推定するのに必要なイベント前の年数


def _detrend_design(st, post_terms):
    """積み×作家 FE + 積み×年 FE + 積みごとの処置作家トレンド (t-E) + post_terms。"""
    fe_a = pd.get_dummies(st["stack"].astype(str) + "|" + st["artist"], drop_first=True, dtype=float)
    fe_t = pd.get_dummies(st["stack"].astype(str) + "|" + st["year"].astype(str), drop_first=True, dtype=float)
    rel = st["k"].fillna(0.0)
    tr = pd.DataFrame({f"trend_s{s}": ((st["stack"] == s) & (st["treated"] == 1)) * rel
                       for s in st["stack"].unique()}, dtype=float)
    Z = pd.concat([post_terms, tr, fe_a, fe_t], axis=1)
    return sm.add_constant(Z.loc[:, Z.std() > 0])


def _fit(st, Z):
    w = 1 / (st["var"] + st["var"].median())
    groups = pd.factorize(st["artist"])[0]
    res = sm.WLS(st["y"].to_numpy(), Z.to_numpy(), weights=w.to_numpy()).fit(
        cov_type="cluster", cov_kwds={"groups": groups})
    G = len(np.unique(groups))
    return res, list(Z.columns), G, stats.t.ppf(0.975, G - 1)


def estimate_detrended(st):
    """(a) 動的: k=0..POST のダミーのみ(事前期間はトレンド推定に使う)
       (b) トレンドブレイク: post(段差) + post×k(傾きの変化)。"""
    pre_n = st[st["treated"] == 1].groupby("stack")["k"].apply(lambda k: (k < 0).sum())
    keep = pre_n[pre_n >= MIN_PRE_DETREND].index
    st = st[st["stack"].isin(keep)].copy()
    if st.empty:
        return None
    post = (st["k"] >= 0).astype(float)
    # (a)
    D = pd.DataFrame({f"k{k}": (st["k"] == k).astype(float) for k in range(0, POST + 1)})
    res, names, G, tc = _fit(st, _detrend_design(st, D))
    rows = [{"k": k, "beta": res.params[names.index(f"k{k}")], "se": res.bse[names.index(f"k{k}")],
             "n_events": int((st["k"] == k).sum())} for k in range(0, POST + 1) if f"k{k}" in names]
    tab = pd.DataFrame(rows)
    tab["lo"] = tab["beta"] - tc * tab["se"]; tab["hi"] = tab["beta"] + tc * tab["se"]
    # (b)
    B = pd.DataFrame({"jump": post, "slope_change": post * st["k"].fillna(0.0)})
    rb, nb, _, _ = _fit(st, _detrend_design(st, B))
    out = {"n_events": len(keep), "clusters": G}
    for c in ["jump", "slope_change"]:
        j = nb.index(c)
        out[c] = rb.params[j]; out[c + "_se"] = rb.bse[j]
        out[c + "_p"] = float(2 * stats.t.sf(abs(rb.params[j] / rb.bse[j]), G - 1))
    # 事前トレンドの平均(処置作家の年あたり、市場比)
    tr = [c for c in nb if c.startswith("trend_s")]
    out["pre_trend_mean"] = float(np.mean([rb.params[nb.index(c)] for c in tr]))
    return tab, out


def plot_detrended(dres, path):
    keys = [k for k in dres if dres[k] is not None]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.4 * len(keys), 4.0), sharey=True, squeeze=False)
    title = {"gallery": "ギャラリー所属開始", "museum": "美術館収蔵", "museum_exKusama": "美術館収蔵(草間を除く)"}
    for ax, key in zip(axes[0], keys):
        tab, o = dres[key]
        ax.fill_between(tab["k"], tab["lo"], tab["hi"], color=C_SERIES, alpha=0.15, lw=0, label="95% (作家クラスタ)")
        ax.plot(tab["k"], tab["beta"], color=C_SERIES, lw=2, marker="o", ms=5, label="事前トレンドの延長線との差")
        ax.axhline(0, color=C_MUTED, lw=1)
        ax.set_title(f"{title[key]}(イベント {o['n_events']} 件)\n段差 {o['jump']:+.2f} (p={o['jump_p']:.2f})"
                     f" / 傾き変化 {o['slope_change']:+.3f}/年 (p={o['slope_change_p']:.2f})", loc="left", fontsize=9)
        ax.set_xlabel("イベントからの年数"); ax.set_xticks(range(0, POST + 1))
        ax.grid(color=C_GRID, lw=0.8)
    axes[0][0].set_ylabel("品質調整済み価格指数の差(log)")
    axes[0][0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot(results, path):
    kinds = [k for k in results if results[k] is not None]
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 4.2), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        tab, summ, used = results[kind]
        ax.fill_between(tab["k"], tab["lo"], tab["hi"], color=C_SERIES, alpha=0.15, lw=0, label="95% (作家クラスタ)")
        ax.plot(tab["k"], tab["beta"], color=C_SERIES, lw=2, marker="o", ms=5, label="対照作家との差")
        ax.axhline(0, color=C_MUTED, lw=1); ax.axvline(-0.5, color=C_TEXT2, lw=1, ls=":")
        label = {"gallery": "ギャラリー所属開始", "museum": "美術館収蔵"}[kind]
        ax.set_title(f"{label}(イベント {len(used)} 件)\n事後平均 {summ['post_avg']:+.2f} (p={summ['post_avg_p']:.2f})"
                     f" / 事前トレンド p={summ['pretrend_p']:.2f}", loc="left", fontsize=9)
        ax.set_xlabel("イベントからの年数(-1 を基準 = 0)")
        ax.grid(color=C_GRID, lw=0.8); ax.set_xticks(range(-PRE, POST + 1))
    axes[0][0].set_ylabel("品質調整済み価格指数の差(log)")
    axes[0][0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    with open(paths.model_path(), "rb") as f:
        model = pickle.load(f)
    OUT = paths.out("event_study")
    panel = annual_index(model).merge(lots_per_year(), on=["artist", "year"], how="left")
    panel = panel[panel["n"].fillna(0) >= MIN_LOTS_YEAR]
    events = pd.read_csv(EVENTS_CSV)
    missing = sorted(set(events["artist"]) - set(panel["artist"]))
    if missing:
        print(f"[events] 指数に無い作家(件数不足で除外等): {missing}")

    results = {}
    for kind in ["gallery", "museum"]:
        st, used = build_stacks(panel, events, kind)
        if st is None:
            print(f"[{kind}] 使えるイベント無し"); results[kind] = None; continue
        tab, summ = estimate(st)
        results[kind] = (tab, summ, used)
        tab.to_csv(os.path.join(OUT, f"event_study_{kind}.csv"), index=False)
        used.to_csv(os.path.join(OUT, f"event_study_{kind}_events.csv"), index=False)
        print(f"\n=== {kind}: イベント {len(used)} 件 / 作家 {summ['clusters']} / 観測 {summ['n_obs']}")
        print(used.to_string(index=False))
        print(tab[["k", "beta", "se", "lo", "hi", "pct", "n_events"]].round(3).to_string(index=False))
        print(f"  事後平均(k=0..{POST}) = {summ['post_avg']:+.3f} (se {summ['post_avg_se']:.3f}, p={summ['post_avg_p']:.3f})"
              f"  ≈ {np.exp(summ['post_avg'])-1:+.0%}")
        print(f"  事前トレンド検定(k=-{PRE}..-2 = 0): F={summ['pretrend_F']:.2f}, p={summ['pretrend_p']:.3f}")
    plot(results, os.path.join(OUT, "4_event_study.png"))

    # ---- トレンド調整版(+ 美術館は草間を除いた頑健性チェック) ----
    dres, rows = {}, []
    specs = [("gallery", events), ("museum", events),
             ("museum_exKusama", events[events["artist"] != "Yayoi Kusama"])]
    for key, ev in specs:
        st, _ = build_stacks(panel, ev, key.split("_")[0])
        dres[key] = estimate_detrended(st) if st is not None else None
        if dres[key] is None:
            continue
        tab, o = dres[key]
        tab.to_csv(os.path.join(OUT, f"event_study_detrended_{key}.csv"), index=False)
        rows.append({"spec": key, **{k: o[k] for k in ["n_events", "clusters", "pre_trend_mean", "jump",
                                                        "jump_se", "jump_p", "slope_change",
                                                        "slope_change_se", "slope_change_p"]}})
    summ = pd.DataFrame(rows).set_index("spec")
    summ.to_csv(os.path.join(OUT, "event_study_detrended_summary.csv"))
    print("\n=== トレンド調整版(処置作家のイベント前トレンドを延長して差し引く)")
    print(summ.round(3).to_string())
    plot_detrended(dres, os.path.join(OUT, "5_event_study_detrended.png"))
    print(f"\n[out] {OUT}/4_event_study.png, 5_event_study_detrended.png, event_study_*.csv")


if __name__ == "__main__":
    main()
