# Art_Pricing: 作品価格モデル

## 使い方
```
cd ~/Valuation/Art_Pricing
python3 run_all.py            # 変更があった手法だけ実行 → 手法の比較・作品の予測 → reports/ に最新の PDF
python3 run_all.py --force    # 変更が無くても全部やり直す
python3 run_all.py hedonic    # 手法を指定(手法の比較・作品の予測は毎回最後に)
```

## フォルダ
| フォルダ | 中身 |
|---|---|
| `run_all.py` | 一括実行。ふだんはこれだけ |
| `input/` | 入力シートと設定(全手法で共通)。類似作品・作品群スクリーニング・作品の予測の Excel、バックテストの条件 `backtest_config.json` |
| `data/` | 原本 `raw/`・作家別 CSV `clean/`・為替や生年やギャラリーの一覧 `reference/`(全手法で共通) |
| `reports/` | 最新の PDF(モデル解説・バックテスト・手法の比較・作品の予測・エスティメート上振れの検証)。実行のたびに上書き |
| `common/code/` | 共通のコード: `paths.py`(フォルダ管理)・`run_method.py`(1 手法の実行)・`ingest/`(取り込み)・`compare_methods.py`・`predict_work.py` |
| `common/results/<日時>/` | 手法の比較・作品の予測の結果 |
| `hedonic/` `hedonic_est/` `gradient_boosting/` | 手法ごとの `code/` と日付付きの `results/<日時>/` |

結果フォルダは、コード・データ・入力シートが前回から変わったときだけ新しく作られる(`run_info.json` に日時・コミット・指紋・メモ)。
