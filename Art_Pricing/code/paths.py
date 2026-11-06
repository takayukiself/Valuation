# -*- coding: utf-8 -*-
"""
Art_Pricing のフォルダ構成と、日付付き結果フォルダの管理(全スクリプトが最初に import する)
==========================================================================================
    Art_Pricing/
      data/raw/<スナップショット>/   スプレッドシートからダウンロードした Excel(原本)
      data/clean/                   作家別 CSV(ingest_sheets.py の出力。モデルはこれを読む)
      data/reference/               為替レート・ギャラリー所属/美術館収蔵の一覧
      data/proposal_input/          提案書の入力シート input.xlsx と作品画像 images/(現在は使っていない)
      input/                        解説 PDF 用の入力シート(類似作品_入力.xlsx)
      code/                         コード(このファイルがある所)
      results/<YYYY-MM-DD_HHMM>/    実行ごとの結果(run_all.py または fit.py が作る)

結果フォルダの決まり:
  - 環境変数 ART_PRICING_RUN があればそのフォルダ(run_all.py が各ステップに渡す)
  - 無ければ results/ の中で一番新しいフォルダ(提案書・予測・レポートの単独実行)
  - モデルを推定し直す fit.py を単独で実行したときは、新しいフォルダを作る
"""
import os, sys, glob, json, hashlib, datetime, subprocess

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
for _d in ("ingest", "model", "validation", "analysis", "report", "proposal"):
    if os.path.join(CODE, _d) not in sys.path:
        sys.path.insert(0, os.path.join(CODE, _d))

DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
CLEAN = os.path.join(DATA, "clean")
REF = os.path.join(DATA, "reference")
PROPOSAL_IN = os.path.join(DATA, "proposal_input")
INPUT = os.path.join(ROOT, "input")                 # 入力シート(類似作品の条件など)。code・data と並ぶフォルダ
RESULTS = os.path.join(ROOT, "results")
ENV = "ART_PRICING_RUN"
INFO = "run_info.json"

# 結果フォルダ内の分類
SUB = {
    "model": "model",                 # model.pkl
    "tables": "tables",               # 推定結果の CSV
    "figures": "figures",             # 全体の図
    "artists": "figures/artists",     # 作家ごとの図
    "backtest": "backtest",
    "event_study": "event_study",
    "gallery": "gallery",             # ギャラリーの格と価格指数
    "comparables": "comparables",     # 類似作品のトレンド
    "screening": "screening",         # 上昇トレンドの作品群のスクリーニング
    "report": "report",               # 解説 PDF
    "predictions": "predictions",     # predict.py の出力
    "internal_buy": "社内/仕入れ判断",  # 社内資料(取得原価・粗利を含む)
    "internal_price": "社内/価格設定",
    "proposals": "顧客提案",           # 顧客向け提案書
}


def latest_raw():
    """data/raw/ の中で名前が一番後ろ(= 新しい)のスナップショット。"""
    ds = sorted(d for d in glob.glob(os.path.join(RAW, "*")) if os.path.isdir(d))
    return ds[-1] if ds else None


def runs():
    return sorted(d for d in glob.glob(os.path.join(RESULTS, "[0-9]*"))
                  if os.path.isdir(d) and not d.endswith("_failed"))


def run_dir():
    if os.environ.get(ENV):
        return os.environ[ENV]
    r = runs()
    if not r:
        raise SystemExit("results/ に結果が無い。先に python3 code/run_all.py を実行する。")
    return r[-1]


def out(kind):
    """今の結果フォルダの中の分類フォルダ(無ければ作る)。"""
    p = os.path.join(run_dir(), SUB[kind])
    os.makedirs(p, exist_ok=True)
    return p


def model_path():
    return os.path.join(run_dir(), SUB["model"], "model.pkl")


# ---------------- 変更の検出 ----------------
def _hash_files(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(os.path.relpath(f, ROOT).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def fingerprint():
    """コードとデータの指紋。どれかが変わると値が変わる(run_all.py が前回と比べる)。"""
    code = [f for f in glob.glob(os.path.join(CODE, "**", "*"), recursive=True)
            if f.endswith((".py", ".json")) and "__pycache__" not in f]
    raw = latest_raw()
    return {
        "code": _hash_files(code),
        "data_clean": _hash_files(glob.glob(os.path.join(CLEAN, "*.csv"))),
        "data_raw": _hash_files(glob.glob(os.path.join(raw, "*"))) if raw else None,
        "data_reference": _hash_files(glob.glob(os.path.join(REF, "*"))),
        "data_input": _hash_files(glob.glob(os.path.join(INPUT, "*.xlsx"))),
    }


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def read_info(run):
    p = os.path.join(run, INFO)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def new_run(note=""):
    """results/<日時>/ を作り、実行情報(日時・コードのコミット・データの指紋)を書き、以後の出力先にする。"""
    name = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        path += datetime.datetime.now().strftime("%S")
    os.makedirs(path)
    raw = latest_raw()
    info = {
        "作成日時": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "未コミットのコード変更": bool(_git("status", "--porcelain", "--", "code")),
        "データ(原本)": os.path.relpath(raw, ROOT) if raw else None,
        "作家 CSV の数": len(glob.glob(os.path.join(CLEAN, "*.csv"))),
        "指紋": fingerprint(),
        "メモ": note,
    }
    with open(os.path.join(path, INFO), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    os.environ[ENV] = path
    return path
