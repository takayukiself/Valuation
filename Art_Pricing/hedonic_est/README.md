# hedonic_est: ヘドニック回帰 + オークションハウスのエスティメート

hedonic のモデル(hedonic/code/model/h3.py)に、出品前のエスティメート(Est_low / Est_high)を説明変数として加える手法。
- est_model.py: h3 の読み込みと設計行列を差し替える / fit_est.py: 推定 / backtest_est.py: バックテスト(エスティメートを隠した予測も)
- premium_signal.py: エスティメートに対する上振れで作家の相場の伸びを予測できるかの検証

このフォルダには code/ と results/(日付付きの結果)だけを置く。入力シートは Art_Pricing/input/、データは Art_Pricing/data/、
実行は Art_Pricing で `python3 run_all.py`(この手法だけなら `python3 run_all.py hedonic_est`)。
