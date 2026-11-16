# -*- coding: utf-8 -*-
"""hedonic_est の推定: est_model で h3 を差し替えてから hedonic の fit.py をそのまま実行する。"""
import est_model                                   # noqa: F401  (h3 にエスティメートの列を足す)
import fit

if __name__ == "__main__":
    fit.main()
