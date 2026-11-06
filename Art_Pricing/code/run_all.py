# -*- coding: utf-8 -*-
"""
取り込み → 推定 → 検証 → 解説 PDF を一括で実行し、results/<日時>/ に結果をまとめる
==============================================================================
    python3 code/run_all.py                  # コードかデータが前回から変わっていれば実行
    python3 code/run_all.py --force          # 変わっていなくても実行
    python3 code/run_all.py --memo "σ を作家×種別に変更"   # 実行情報にメモを残す
    python3 code/run_all.py --skip-backtest  # バックテスト(約 5 分)を省く

手順:
  0. data/raw/ の最新スナップショットが前回から変わっていれば ingest_sheets.py で data/clean/ を、
     extract_galleries.py でギャラリーの所属の推移(data/reference/gallery_history.csv)を作り直す
  1. 前回の結果(results/ の最新フォルダ)とコード・データの指紋を比べ、同じなら何もしない
  2. results/<YYYY-MM-DD_HHMM>/ を作り、fit → event_study → backtest → gallery_tier → comparables → screening → build_report を順に実行
  3. 途中で失敗したら、そのフォルダ名の末尾に _failed を付ける
"""
import os, sys, argparse, subprocess, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                      # noqa: E402

STEPS = [
    ("推定", "model/fit.py"),
    ("ギャラリー・美術館の効果", "analysis/event_study.py"),
    ("バックテスト", "validation/backtest.py"),
    ("ギャラリーの格", "analysis/gallery_tier.py"),
    ("類似作品のトレンド", "analysis/comparables.py"),
    ("上昇トレンドの作品群", "analysis/screening.py"),
    ("解説 PDF", "report/build_report.py"),
]


def run(script, env, *args):
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(paths.CODE, script), *args], env=env, cwd=paths.ROOT)
    return r.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description="Art_Pricing の一括実行")
    ap.add_argument("--force", action="store_true", help="変更が無くても実行する")
    ap.add_argument("--memo", default="", help="実行情報(run_info.json)に残すメモ")
    ap.add_argument("--skip-backtest", action="store_true")
    a = ap.parse_args()

    prev = paths.read_info(paths.runs()[-1]) if paths.runs() else {}
    fp_prev = prev.get("指紋", {})

    # 0. 原本が変わっていれば取り込み直す
    raw = paths.latest_raw()
    fp = paths.fingerprint()
    if raw and (fp["data_raw"] != fp_prev.get("data_raw") or not os.listdir(paths.CLEAN)):
        print(f"[run_all] 原本 {os.path.relpath(raw, paths.ROOT)} が前回と違うので取り込み直す")
        code, _ = run("ingest/ingest_sheets.py", os.environ.copy(), "--local", raw)
        code = code or run("ingest/extract_galleries.py", os.environ.copy(), "--local", raw)[0]
        if code:
            raise SystemExit("[run_all] 取り込みに失敗")
        fp = paths.fingerprint()

    if raw and not os.path.exists(os.path.join(paths.REF, "gallery_history.csv")):
        run("ingest/extract_galleries.py", os.environ.copy(), "--local", raw)
        fp = paths.fingerprint()

    # 1. 変更の確認
    if fp == fp_prev and not a.force:
        print(f"[run_all] コード・データとも前回({os.path.basename(paths.runs()[-1])})から変更なし。"
              "やり直すなら --force")
        return
    changed = [k for k in fp if fp[k] != fp_prev.get(k)] if fp_prev else ["初回"]
    memo = a.memo or ("変更: " + ", ".join(changed))

    # 2. 新しい結果フォルダで各ステップ
    run_path = paths.new_run(memo)
    print(f"[run_all] 結果フォルダ: {os.path.relpath(run_path, paths.ROOT)}({memo})")
    env = os.environ.copy(); env[paths.ENV] = run_path
    for name, script in STEPS:
        if a.skip_backtest and "backtest" in script:
            print(f"[run_all] {name}: 省略")
            continue
        print(f"\n[run_all] ===== {name}({script}) =====", flush=True)
        code, sec = run(script, env)
        if code:
            os.rename(run_path, run_path + "_failed")
            raise SystemExit(f"[run_all] {name} で失敗。結果フォルダは {os.path.basename(run_path)}_failed")
        print(f"[run_all] {name}: 完了({sec:.0f} 秒)")
    print(f"\n[run_all] 完了: {os.path.relpath(run_path, paths.ROOT)}")


if __name__ == "__main__":
    main()
