# -*- coding: utf-8 -*-
"""Диагностика абляции: за счёт чего CatBoost на «сырых» признаках сильнее плана ПР2;
поведение модели с категорией club на новых клубах (25/26).

Синхронизировано с run_pr3.py и кодом ПР2: load_season, log_value,
club_main; корень проекта и путь к final.xlsx определяются в features.py."""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from catboost import CatBoostRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (CAT_RAW, NUM_FULL, NUM_RAW, SRC, ClubTierTransformer,
                      add_features, clean, load_season)

RS = 42

raw = clean(load_season(SRC, "24-25"))          # как в run_pr3: season, club_main
raw["log_value"] = np.log1p(raw["market_value_mln"])
y = raw["log_value"].to_numpy()
X = raw.drop(columns=["market_value_mln", "log_value", "season"])
cv = GroupKFold(5)
splits = list(cv.split(X, y, groups=raw["player"]))

def cb():
    return CatBoostRegressor(random_seed=RS, verbose=0, allow_writing_files=False,
                             depth=4, learning_rate=0.03, iterations=500, l2_leaf_reg=4)

def cv_mae(num_cols, cat_cols, tag):
    df_in = af
    est = cb()
    est.set_params(cat_features=list(cat_cols))
    # ручная CV: передаем DataFrame с нужными столбцами
    maes = []
    for tr, te in splits:
        m = cb(); m.set_params(cat_features=list(cat_cols))
        m.fit(df_in.iloc[tr][num_cols + cat_cols], y[tr])
        pred = m.predict(df_in.iloc[te][num_cols + cat_cols])
        maes.append(float(np.mean(np.abs(y[te] - pred))))
    print(f"{tag:52s} MAE(log) = {np.mean(maes):.3f} ± {np.std(maes):.3f}")
    return float(np.mean(maes))

# ориентиры из основного прогона (run_pr3.py): план ПР2 -> M9 = 0.428,
# сырые столбцы -> A2 = 0.401; ниже — декомпозиция: что даёт гранулярность
# клуба, что -- полнота голевых метрик
af = add_features(X)   # все исходные + engineered столбцы
tier = ClubTierTransformer().fit(af, y)
af["club_tier"] = tier.transform(af)["club_tier"]   # диагностический прогон: параметры на всем train

print("--- декомпозиция прироста «сырых» признаков (числа + категории) ---")
# (a) план ПР2 + club/position как категории (гранулярность)
num_plan = NUM_FULL
cv_mae(num_plan, ["club", "position", "age_group"], "план ПР2 + club+position (гранулярные кат.)")
cv_mae(num_plan, ["club_tier", "position", "age_group"], "план ПР2 + position гранулярная")
cv_mae(num_plan, ["club", "position_group", "age_group"], "план ПР2 + club гранулярный")
# (b) план ПР2 + полные голевые (gls, ast, xg, xA) + min без cap
num_ext = num_plan + ["gls", "ast", "xg", "xA", "min"]
cv_mae(num_ext, ["club_tier", "position_group", "age_group"], "план + gls/ast/xg/xA/min (полные голевые)")

print("\n--- устойчивость к новым клубам: fit 24-25 -> predict 25-26 ---")
d25 = clean(load_season(SRC, "25-26"))
d25["log_value"] = np.log1p(d25["market_value_mln"])
X25 = d25.drop(columns=["market_value_mln", "log_value", "season"])
y25 = d25["log_value"].to_numpy()
m = cb(); m.set_params(cat_features=CAT_RAW)
m.fit(X[NUM_RAW + CAT_RAW], y)
try:
    p = m.predict(X25[NUM_RAW + CAT_RAW])
    new_clubs = X25[X25["club_main"].isin(["Burnley", "Leeds United", "Sunderland"])]
    idx = np.asarray(new_clubs.index)
    print("predict по 25/26: OK; MAE(log) на 25/26 =", round(float(np.mean(np.abs(y25 - p))), 3))
    err_new = float(np.mean(np.abs(y25[idx] - p[idx])))
    err_old = float(np.mean(np.abs(np.delete(y25, idx) - np.delete(p, idx))))
    print(f"MAE(log) новые клубы (n={len(idx)}): {err_new:.3f}; известные клубы: {err_old:.3f}")
except Exception as e:
    print("predict по 25/26 упал:", type(e).__name__, str(e)[:300])
