# -*- coding: utf-8 -*-
"""
フォルダ構成と results/<日時>/ の管理。全スクリプトが最初に import。

    Art_Pricing/
      run_all.py
      input/                        入力シート・設定(全手法共通)
      data/raw/<スナップショット>/  ダウンロードした Excel
      data/clean/                   作家別 CSV(ingest_sheets.py)
      data/reference/               為替・生年・ギャラリー/美術館
      reports/                      最新 PDF のコピー
      common/code/  common/results/<日時>/
      hedonic/ hedonic_est/ gradient_boosting/   code/ と results/<日時>/

METHOD: 環境変数 ART_PRICING_METHOD、なければスクリプトの場所(hedonic/code/... -> hedonic)。
結果フォルダ: ART_PRICING_RUN -> その手法の results/ 最新。fit.py 単独実行時は新規作成。
"""
import os, sys, glob, json, hashlib, datetime, subprocess

COMMON_CODE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(COMMON_CODE))   # Art_Pricing
METHODS = ["hedonic", "hedonic_est", "gradient_boosting"]


def _detect_method():
    if os.environ.get("ART_PRICING_METHOD"):
        return os.environ["ART_PRICING_METHOD"]
    for p in (sys.argv[0] if sys.argv and sys.argv[0] else "", os.getcwd()):
        rel = os.path.relpath(os.path.abspath(p), PROJECT).split(os.sep)
        if rel and rel[0] in METHODS + ["common"]:
            return rel[0]
    return "hedonic"


METHOD = _detect_method()
ROOT = os.path.join(PROJECT, METHOD)                # 結果は ROOT/results/
CODE = os.path.join(ROOT, "code")
# 探索順: 自分の code/ -> common -> hedonic(モデル・解説の部品) -> ほかの手法
SHARED_CODE = [COMMON_CODE] + [os.path.join(PROJECT, m, "code") for m in METHODS if m != METHOD]
for _c in [CODE] + SHARED_CODE:
    for _d in ("ingest", "model", "validation", "analysis", "report", "proposal"):
        if os.path.isdir(os.path.join(_c, _d)) and os.path.join(_c, _d) not in sys.path:
            sys.path.append(os.path.join(_c, _d))
for _c in [CODE] + SHARED_CODE:
    if os.path.isdir(_c) and _c not in sys.path:
        sys.path.append(_c)
if CODE in sys.path:
    sys.path.remove(CODE)
sys.path.insert(0, CODE)

# run_method.py のステップ。パスは code/ 基準(なければ SHARED_CODE)
STEPS = {
    "hedonic": [("推定", "model/fit.py"), ("ギャラリー・美術館の効果", "analysis/event_study.py"),
                ("バックテスト", "validation/backtest.py"), ("ギャラリーの格", "analysis/gallery_tier.py"),
                ("類似作品のトレンド", "analysis/comparables.py"), ("上昇トレンドの作品群", "analysis/screening.py"),
                ("解説 PDF", "report/build_report.py")],
    "hedonic_est": [("推定(エスティメート込み)", "fit_est.py"), ("バックテスト", "backtest_est.py"),
                    ("エスティメートに対する上振れ(相場の勢い)", "premium_signal.py")],
    "gradient_boosting": [("推定とバックテスト", "gb_model.py")],
    "common": [("手法の比較", "compare_methods.py"), ("作品の予測(エスティメートあり・なし)", "predict_work.py")],
}.get(METHOD, [])

DATA = os.path.join(PROJECT, "data")               # 全手法で共通
RAW = os.path.join(DATA, "raw")
CLEAN = os.path.join(DATA, "clean")
REF = os.path.join(DATA, "reference")
PROPOSAL_IN = os.path.join(DATA, "proposal_input")
INPUT = os.path.join(PROJECT, "input")              # 入力シート・設定
REPORTS = os.path.join(PROJECT, "reports")          # 最新 PDF のコピー先
RESULTS = os.path.join(ROOT, "results")
ENV = "ART_PRICING_RUN"
INFO = "run_info.json"

# 結果フォルダ内の分類
SUB = {
    "premium": "premium",             # エスティメートに対する上振れの検証(hedonic_est)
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
    "comparison": "comparison",       # 手法の比較
    "predictions": "predictions",     # predict.py の出力
    "internal_buy": "社内/仕入れ判断",  # 社内資料(取得原価・粗利あり)
    "internal_price": "社内/価格設定",
    "proposals": "顧客提案",           # 顧客向け提案書
}


def latest_raw():
    """data/raw/ で名前が最後のスナップショット。"""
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
        raise SystemExit(f"{METHOD}/results/ に結果が無い。先に Art_Pricing で python3 run_all.py を実行する。")
    return r[-1]


def out(kind):
    """結果フォルダ内の分類フォルダ(なければ作る)。"""
    p = os.path.join(run_dir(), SUB[kind])
    os.makedirs(p, exist_ok=True)
    return p


def find_script(rel):
    """code/ になければ SHARED_CODE から。"""
    for c in [CODE] + SHARED_CODE:
        if os.path.exists(os.path.join(c, rel)):
            return os.path.join(c, rel)
    raise FileNotFoundError(rel)


def latest_run_of(method):
    """他の手法の最新の結果フォルダ。"""
    r = sorted(d for d in glob.glob(os.path.join(PROJECT, method, "results", "[0-9]*"))
               if os.path.isdir(d) and not d.endswith("_failed"))
    return r[-1] if r else None


def model_path():
    return os.path.join(run_dir(), SUB["model"], "model.pkl")


# ---------------- 変更の検出 ----------------
def _hash_files(files):
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(os.path.relpath(f, PROJECT).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def fingerprint():
    """コードとデータの指紋(前回と比べて変更を検出)。"""
    # 自分・common・hedonic のコード。common は全手法
    dep = [CODE, COMMON_CODE] + ([os.path.join(PROJECT, m, "code") for m in METHODS] if METHOD == "common"
                                 else [os.path.join(PROJECT, "hedonic", "code")])
    code = [f for c in dict.fromkeys(dep) for f in glob.glob(os.path.join(c, "**", "*"), recursive=True)
            if f.endswith((".py", ".json")) and "__pycache__" not in f]
    raw = latest_raw()
    return {
        "code": _hash_files(code),
        "data_clean": _hash_files(glob.glob(os.path.join(CLEAN, "*.csv"))),
        "data_raw": _hash_files(glob.glob(os.path.join(raw, "*"))) if raw else None,
        "data_reference": _hash_files(glob.glob(os.path.join(REF, "*"))),
        "data_input": _hash_files(glob.glob(os.path.join(INPUT, "*.xlsx")) + glob.glob(os.path.join(INPUT, "*.json"))),
        # common は各手法の最新結果を読むので、それも指紋に入れる
        **({"upstream": {m: os.path.basename(latest_run_of(m) or "") for m in METHODS}} if METHOD == "common" else {}),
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
    """results/<日時>/ を作り run_info.json(日時・コミット・指紋)を書く。以後の出力先。"""
    name = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(RESULTS, name)
    if os.path.exists(path):
        path += datetime.datetime.now().strftime("%S")
    os.makedirs(path)
    raw = latest_raw()
    info = {
        "作成日時": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "未コミットのコード変更": bool(_git("status", "--porcelain", "--", "code", os.path.relpath(COMMON_CODE, ROOT))),
        "データ(原本)": os.path.relpath(raw, PROJECT) if raw else None,
        "作家 CSV の数": len(glob.glob(os.path.join(CLEAN, "*.csv"))),
        "指紋": fingerprint(),
        "メモ": note,
    }
    with open(os.path.join(path, INFO), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    os.environ[ENV] = path
    return path
