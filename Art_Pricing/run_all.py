# -*- coding: utf-8 -*-
"""
Art_Pricing の一括実行(ふだんはこれだけ)
=========================================
    cd Art_Pricing
    python3 run_all.py                       # 変更があった手法だけ実行 → 手法の比較・作品の予測 → reports/ に PDF を集める
    python3 run_all.py hedonic               # 手法を指定(複数可: hedonic hedonic_est gradient_boosting)
    python3 run_all.py --force               # 変更が無くても実行
    python3 run_all.py --memo "メモ"          # 各結果フォルダの run_info.json に残す
    python3 run_all.py --skip-backtest       # バックテストを省く(手法の比較は前回のバックテストのまま)

順番: hedonic → hedonic_est → gradient_boosting → common(手法の比較・作品の予測)
    hedonic_est・gradient_boosting・common は hedonic の結果を使うので、この順で実行する。
    手法ごとの中身は common/code/run_method.py と common/code/paths.py の STEPS。
最後に、各手法の最新の結果フォルダの PDF を reports/ にコピーする(同じ名前で上書き。元は results/ に残る)。
"""
import os, sys, glob, shutil, argparse, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["hedonic", "hedonic_est", "gradient_boosting"]
REPORTS = os.path.join(HERE, "reports")
# reports/ に集める PDF: (手法, 結果フォルダ内の場所, reports/ での名前)
PDFS = [("hedonic", "report/Art_Pricing_モデル解説_*.pdf", "モデル解説.pdf"),
        ("hedonic", "backtest/backtest_report.pdf", "バックテスト_ヘドニック.pdf"),
        ("hedonic_est", "backtest/backtest_report.pdf", "バックテスト_ヘドニック+エスティメート.pdf"),
        ("hedonic_est", "premium/エスティメート上振れの検証.pdf", "エスティメート上振れの検証.pdf"),
        ("common", "comparison/手法の比較.pdf", "手法の比較.pdf"),
        ("common", "predictions/作品の予測.pdf", "作品の予測.pdf")]


def latest(method):
    r = sorted(d for d in glob.glob(os.path.join(HERE, method, "results", "[0-9]*"))
               if os.path.isdir(d) and not d.endswith("_failed"))
    return r[-1] if r else None


def collect():
    os.makedirs(REPORTS, exist_ok=True)
    lines = []
    for m, pat, name in PDFS:
        run = latest(m)
        src = sorted(glob.glob(os.path.join(run, pat))) if run else []
        if not src:
            continue
        shutil.copy2(src[-1], os.path.join(REPORTS, name))
        lines.append(f"  {name:<34} ← {os.path.relpath(src[-1], HERE)}")
    print("\n[run_all] reports/ に最新の PDF を集めた:\n" + "\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description="Art_Pricing の一括実行")
    ap.add_argument("methods", nargs="*", help="hedonic / hedonic_est / gradient_boosting(省略で全部)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--memo", default="")
    ap.add_argument("--skip-backtest", action="store_true")
    a = ap.parse_args()
    bad = [m for m in a.methods if m not in METHODS + ["common"]]
    if bad:
        ap.error(f"知らない手法: {bad}(選べるのは {METHODS})")
    todo = [m for m in METHODS if not a.methods or m in a.methods] + ["common"]
    flags = (["--force"] if a.force else []) + (["--memo", a.memo] if a.memo else []) + \
            (["--skip-backtest"] if a.skip_backtest else [])
    for m in todo:
        print(f"\n[run_all] ==================== {m} ====================", flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, "common", "code", "run_method.py"), m, *flags], cwd=HERE)
        if r.returncode:
            collect()
            raise SystemExit(f"[run_all] {m} で失敗。以降は実行していない。")
    collect()


if __name__ == "__main__":
    main()
