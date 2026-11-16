# -*- coding: utf-8 -*-
"""
1 つの手法(または共通)を実行し、その results/<日時>/ に結果をまとめる。普段は Art_Pricing/run_all.py から呼ばれる
==============================================================================
    python3 common/code/run_method.py hedonic            # コードかデータが前回から変わっていれば実行
    python3 common/code/run_method.py hedonic --force    # 変わっていなくても実行
    python3 common/code/run_method.py hedonic --memo "σ を作家×種別に変更"   # 実行情報にメモを残す
    python3 common/code/run_method.py hedonic --skip-backtest               # バックテストを省く
    手法: hedonic / hedonic_est / gradient_boosting / common(手法の比較・作品の予測)

手順:
  0. data/raw/ の最新スナップショットが前回の取り込みから変わっていれば ingest_sheets.py で data/clean/ を、
     extract_galleries.py でギャラリーの所属の推移(data/reference/gallery_history.csv)を作り直す
     (どのスナップショットを取り込んだかは data/clean/_raw_fingerprint.txt に残す。全手法で共通)
  1. 前回の結果(results/ の最新フォルダ)とコード・データの指紋を比べ、同じなら何もしない
  2. results/<YYYY-MM-DD_HHMM>/ を作り、paths.STEPS の手順を順に実行
  3. 途中で失敗したら、そのフォルダ名の末尾に _failed を付ける
"""
import os, sys, argparse, subprocess, time

if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    os.environ["ART_PRICING_METHOD"] = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths                                      # noqa: E402

STEPS = paths.STEPS                               # 手法ごとのステップは paths.py で定義


def run(script, env, *args):
    t0 = time.time()
    r = subprocess.run([sys.executable, paths.find_script(script), *args], env=env, cwd=paths.ROOT)
    return r.returncode, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description="Art_Pricing の 1 つの手法の実行")
    ap.add_argument("method", choices=paths.METHODS + ["common"])
    ap.add_argument("--force", action="store_true", help="変更が無くても実行する")
    ap.add_argument("--memo", default="", help="実行情報(run_info.json)に残すメモ")
    ap.add_argument("--skip-backtest", action="store_true")
    a = ap.parse_args()

    prev = paths.read_info(paths.runs()[-1]) if paths.runs() else {}
    fp_prev = prev.get("指紋", {})

    # 0. 原本が変わっていれば取り込み直す
    raw = paths.latest_raw()
    fp = paths.fingerprint()
    stamp = os.path.join(paths.CLEAN, "_raw_fingerprint.txt")
    done = open(stamp).read().strip() if os.path.exists(stamp) else None
    if raw and fp["data_raw"] != done and (done is not None or fp["data_raw"] != fp_prev.get("data_raw")
                                           or not os.listdir(paths.CLEAN)):
        print(f"[{paths.METHOD}] 原本 {os.path.relpath(raw, paths.PROJECT)} が前回と違うので取り込み直す")
        code, _ = run("ingest/ingest_sheets.py", os.environ.copy(), "--local", raw)
        code = code or run("ingest/extract_galleries.py", os.environ.copy(), "--local", raw)[0]
        if code:
            raise SystemExit(f"[{paths.METHOD}] 取り込みに失敗")
        fp = paths.fingerprint()
    if raw:
        open(stamp, "w").write(str(fp["data_raw"]))

    if raw and not os.path.exists(os.path.join(paths.REF, "gallery_history.csv")):
        run("ingest/extract_galleries.py", os.environ.copy(), "--local", raw)
        fp = paths.fingerprint()

    # 1. 変更の確認
    if fp == fp_prev and not a.force:
        print(f"[{paths.METHOD}] コード・データとも前回({os.path.basename(paths.runs()[-1])})から変更なし。"
              "やり直すなら --force")
        return
    changed = [k for k in fp if fp[k] != fp_prev.get(k)] if fp_prev else ["初回"]
    memo = a.memo or ("変更: " + ", ".join(changed))

    # 2. 新しい結果フォルダで各ステップ
    run_path = paths.new_run(memo)
    print(f"[{paths.METHOD}] 結果フォルダ: {os.path.relpath(run_path, paths.PROJECT)}({memo})")
    env = os.environ.copy(); env[paths.ENV] = run_path
    for name, script in STEPS:
        if a.skip_backtest and "backtest" in script:
            print(f"[{paths.METHOD}] {name}: 省略")
            continue
        print(f"\n[{paths.METHOD}] ===== {name}({script}) =====", flush=True)
        code, sec = run(script, env)
        if code:
            os.rename(run_path, run_path + "_failed")
            raise SystemExit(f"[{paths.METHOD}] {name} で失敗。結果フォルダは {os.path.basename(run_path)}_failed")
        print(f"[{paths.METHOD}] {name}: 完了({sec:.0f} 秒)")
    print(f"\n[{paths.METHOD}] 完了: {os.path.relpath(run_path, paths.PROJECT)}")


if __name__ == "__main__":
    main()
