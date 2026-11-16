# gradient_boosting: 勾配ブースティング

作品の属性(と必要ならエスティメート)から価格を学習する機械学習の手法(scikit-learn の HistGradientBoostingRegressor、5 本の分位点)。
- gb_model.py: 推定・バックテスト(エスティメートを隠した予測も)・幅の補正の倍率・説明変数の重要度

このフォルダには code/ と results/(日付付きの結果)だけを置く。入力シートは Art_Pricing/input/、データは Art_Pricing/data/、
実行は Art_Pricing で `python3 run_all.py`(この手法だけなら `python3 run_all.py gradient_boosting`)。
作品ごとの予測(4 手法を並べる)は common/code/predict_work.py。
