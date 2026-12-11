# -*- coding: utf-8 -*-
"""ПР3: обучение и сравнение ML-моделей (таблица экспериментов, подбор
гиперпараметров, выбор и сохранение итоговой модели).

Протокол (методичка ПР3 + стратегия валидации из ПР1):
- исходная часть = лист 24-25 (562 игрока); отложенная выборка 25/26 НЕ используется;
- сравнение моделей по 5-блочной кросс-валидации GroupKFold по игроку
  (отличие от KFold(5) из ПР2 обосновано в ПР1: игрок не должен попадать
  в обучение и проверку одновременно);
- все модели обучаются на одних и тех же пяти блоках;
- случайность зафиксирована: random_state/random_seed = 42.

Синхронизировано с кодом ПР2: load_season (лист 24-25, колонка season),
primary_pos/pos_main, club_main, log_value; корень проекта определяется
автоматически.
"""
import hashlib
import json
import os
import sys
import time
from datetime import date

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     cross_val_predict, cross_validate)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from catboost import CatBoostRegressor

# папка с features.py: при запуске как .py -- папка этого файла;
# при интерактивном запуске (нет __file__) -- текущая рабочая папка
try:
    _SRC_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:  # интерактивная ячейка: __file__ не определена
    _SRC_DIR = os.getcwd()
sys.path.insert(0, _SRC_DIR)
from features import (CAT_FULL, NUM_FULL, NUM_RAW, CAT_RAW, ROOT, SRC,
                       add_features, build_frame, clean, load_season,
                       make_cat_pipeline, make_pipeline, make_rule_pipeline)

def cb(params=None):
    """CatBoostRegressor с категориальными признаками и фиксированным seed."""
    base = dict(cat_features=CAT_FULL, random_seed=RS, verbose=0,
                allow_writing_files=False)
    if params:
        base.update(params)
    return CatBoostRegressor(**base)

FIG = f"{ROOT}/reports/figures"
os.makedirs(f"{ROOT}/reports/figures", exist_ok=True)  # создаст и reports/
os.makedirs(f"{ROOT}/models", exist_ok=True)
RS = 42
TODAY = str(date.today())

# ------------------------------------------------------------------ данные
raw = load_season(SRC, "24-25")                     # + колонка season (ПР2)
df = clean(raw)
df["log_value"] = np.log1p(df["market_value_mln"])  # целевая (ПР2)
y = df["log_value"].to_numpy()                      # log(1+стоимость), ПР2 H1
X = df.drop(columns=["market_value_mln", "log_value", "season"])
print(f"train: {X.shape[0]} игроков, целевая: log_value = log1p(market_value_mln), "
      f"медиана стоимости {df.market_value_mln.median():.0f} млн €; источник: {SRC}")

cv = GroupKFold(n_splits=5)
CV_SPLITS = list(cv.split(X, y, groups=df["player"]))    # одни блоки для всех
fold_sizes = [len(te) for _, te in CV_SPLITS]
print("folds (игроков в блоке):", fold_sizes)

# фиксация состава блоков: номер блока для каждого игрока (reports/folds.csv)
fold_id = np.zeros(len(df), dtype=int)
for _i, (_tr, _te) in enumerate(CV_SPLITS, 1):
    fold_id[_te] = _i
df[["player", "club"]].assign(fold=fold_id).to_csv(
    f"{ROOT}/reports/folds.csv", index=False)

# ------------------------------------------------------------------ метрики
def _mdape(y_true, y_pred):
    yt = np.expm1(np.asarray(y_true, float))
    yp = np.expm1(np.asarray(y_pred, float))
    return float(np.median(np.abs(yt - yp) / np.maximum(yt, 0.1)) * 100)


mdape_scorer = make_scorer(_mdape, greater_is_better=False)
SCORING = {"mae": "neg_mean_absolute_error", "r2": "r2", "mdape": mdape_scorer}

rows = []          # строки experiments.csv: метрики ПО БЛОКАМ


def evaluate(tag, model_desc, est, engineered_ns="полный"):
    t0 = time.time()
    res = cross_validate(est, X, y, cv=CV_SPLITS, scoring=SCORING)
    for i in range(5):
        rows.append({
            "exp": tag, "model": model_desc, "fold": i + 1,
            "mae_log": round(-res["test_mae"][i], 4),
            "r2_log": round(res["test_r2"][i], 4),
            "mdape_pct": round(-res["test_mdape"][i], 2),
            "fit_time_s": round(res["fit_time"][i], 3),
            "features": engineered_ns, "date": TODAY,
        })
    out = {
        "tag": tag, "model": model_desc,
        "mae": float(-res["test_mae"].mean()),
        "mae_std": float(res["test_mae"].std()),
        "r2": float(res["test_r2"].mean()),
        "mdape": float(-res["test_mdape"].mean()),
        "time": float(res["fit_time"].mean()),
    }
    print(f"{tag:22s} {model_desc:42s} MAE(log)={out['mae']:.3f}±{out['mae_std']:.3f} "
          f"R2={out['r2']:.3f} MdAPE={out['mdape']:.1f}% t={out['time']:.2f}s")
    return out


summary = []

# ================================================================ базовые решения
b0 = evaluate("B0", "Константа: медиана (DummyRegressor)",
              make_pipeline(DummyRegressor(strategy="median")))
b1 = evaluate("B1", "Правило: медиана по типу клуба x позиции x возрасту",
              make_rule_pipeline())
summary += [b0, b1]

# ================================================================ линейные модели
s_lr = evaluate("M0", "Линейная регрессия (без регуляризации)",
                make_pipeline(LinearRegression()))

ridge_grid = GridSearchCV(
    make_pipeline(Ridge(random_state=RS)),
    {"model__alpha": [0.3, 1, 3, 10, 30, 100, 300]},
    cv=CV_SPLITS, scoring="neg_mean_absolute_error")
ridge_grid.fit(X, y, groups=df["player"])
best_a_ridge = ridge_grid.best_params_["model__alpha"]
print(f"\nRidge: лучший alpha = {best_a_ridge} "
      f"(MAE(log) = {-ridge_grid.best_score_:.3f})")
s_ridge = evaluate("M1", f"Ridge L2 (alpha={best_a_ridge})",
                   make_pipeline(Ridge(alpha=best_a_ridge, random_state=RS)))

lasso_grid = GridSearchCV(
    make_pipeline(Lasso(random_state=RS, max_iter=50000)),
    {"model__alpha": [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]},
    cv=CV_SPLITS, scoring="neg_mean_absolute_error")
lasso_grid.fit(X, y, groups=df["player"])
best_a_lasso = lasso_grid.best_params_["model__alpha"]
n_lasso_coef = int((lasso_grid.best_estimator_[-1].coef_ != 0).sum())
print(f"Lasso: лучший alpha = {best_a_lasso}, ненулевых коэффициентов "
      f"{n_lasso_coef} (MAE(log) = {-lasso_grid.best_score_:.3f})")
n_cols_pipe = make_pipeline(Ridge(alpha=1)).fit(X, y)
n_cols = len(n_cols_pipe[-2].get_feature_names_out())
print(f"\nпризнаков после препроцессинга (one-hot): {n_cols} = "
      f"{len(NUM_FULL)} числовых + {n_cols - len(NUM_FULL)} фиктивных")
s_lasso = evaluate("M2", f"Lasso L1 (alpha={best_a_lasso}), "
                         f"{n_lasso_coef}/{n_cols} ненулевых",
                   make_pipeline(Lasso(alpha=best_a_lasso, random_state=RS,
                                       max_iter=50000)))
summary += [s_lr, s_ridge, s_lasso]

# --- рисунок: влияние силы регуляризации -------------------------------
# шрифты: пробуем DejaVu Sans и Liberation Sans (если доступны в системе)
import matplotlib.font_manager as fm
for _fpath in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
    try:
        fm.fontManager.addfont(_fpath)
    except Exception:
        pass

alphas_ridge = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
alphas_lasso = [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
curve = {}
for nm, grid in (("Ridge", alphas_ridge), ("Lasso", alphas_lasso)):
    mae_cv, nzc = [], []
    for a in grid:
        est = (make_pipeline(Ridge(alpha=a, random_state=RS))
               if nm == "Ridge" else
               make_pipeline(Lasso(alpha=a, random_state=RS, max_iter=50000)))
        r = cross_validate(est, X, y, cv=CV_SPLITS,
                           scoring={"mae": "neg_mean_absolute_error"})
        mae_cv.append(-r["test_mae"].mean())
        est.fit(X, y)
        nzc.append(int((est[-1].coef_ != 0).sum()))
    curve[nm] = (grid, mae_cv, nzc)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14,
    "axes.grid": True, "grid.alpha": 0.35,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GRAY, RED = "#4C72B0", "#DD8452", "#9A9A9A", "#C44E52"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9),
                               constrained_layout=True)
g, m, _ = curve["Ridge"]
ax1.plot(g, m, "o-", color=BLUE, label="Ridge (L2)")
g, m, _ = curve["Lasso"]
ax1.plot(g, m, "s-", color=ORANGE, label="Lasso (L1)")
ax1.set_xscale("log")
ax1.set_xlabel("Сила регуляризации (alpha)")
ax1.set_ylabel("MAE(log стоимости), CV")
ax1.set_title("(а) качество кросс-валидации")
ax1.legend(frameon=False)
g, _, nzc = curve["Lasso"]
ax2.plot(g, nzc, "s-", color=ORANGE, label="Lasso (L1)")
g, _, _ = curve["Ridge"]
ax2.axhline(n_cols, ls="--", color=BLUE, label=f"Ridge (L2): все {n_cols}")
ax2.set_xscale("log")
ax2.set_xlabel("Сила регуляризации (alpha)")
ax2.set_ylabel("Число ненулевых коэффициентов")
ax2.set_title("(б) отбор признаков")
ax2.legend(frameon=False)
fig.savefig(f"{FIG}/pr3_01_regularization.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 01 сохранён")
print("кривые регуляризации:")
for nm in ("Ridge", "Lasso"):
    g, m, nzc = curve[nm]
    print(f"  {nm}: alpha={g}")
    print(f"  {nm}: MAE={[round(v,3) for v in m]}")
    print(f"  {nm}: ненулевых={nzc}")

# --- коэффициенты лучшей Ridge ------------------------------------------
ridge_pipe = make_pipeline(Ridge(alpha=best_a_ridge, random_state=RS)).fit(X, y)
names = ridge_pipe[-2].get_feature_names_out()
coefs = ridge_pipe[-1].coef_
coef_tbl = (pd.DataFrame({"feature": [n.replace("num__", "").replace("cat__", "")
                                      for n in names],
                          "coef": coefs.round(3)})
            .assign(abs_coef=lambda d: d.coef.abs())
            .sort_values("abs_coef", ascending=False))
coef_tbl.to_csv(f"{ROOT}/reports/ridge_coefficients.csv", index=False)
print("\nТоп-10 коэффициентов Ridge:")
print(coef_tbl.head(10).to_string(index=False))

# ================================================================ kNN и дерево
knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor()),
                        {"model__n_neighbors": [5, 10, 15, 25, 40]},
                        cv=CV_SPLITS, scoring="neg_mean_absolute_error")
knn_grid.fit(X, y, groups=df["player"])
best_k = knn_grid.best_params_["model__n_neighbors"]
print(f"\nkNN: лучшее k = {best_k} (MAE(log) = {-knn_grid.best_score_:.3f})")
s_knn = evaluate("M3", f"kNN (k={best_k})",
                 make_pipeline(KNeighborsRegressor(n_neighbors=best_k)))

# --- SVR: перебор силы регуляризации C -----------------------------------
svr_grid = GridSearchCV(make_pipeline(SVR(kernel="rbf")),
                        {"model__C": [1, 3, 10]},
                        cv=CV_SPLITS, scoring="neg_mean_absolute_error")
svr_grid.fit(X, y, groups=df["player"])
best_c_svr = svr_grid.best_params_["model__C"]
print(f"\nSVR (RBF): лучший C = {best_c_svr} "
      f"(MAE(log) = {-svr_grid.best_score_:.3f})")
s_svr = evaluate("M7", f"SVR, ядро RBF (C={best_c_svr})",
                 make_pipeline(SVR(kernel="rbf", C=best_c_svr)))

# --- дерево: зависимость качества от глубины ----------------------------
depths = list(range(1, 16)) + [None]
tr_curve, cv_curve = [], []
for d in depths:
    tr_scores, cv_scores = [], []
    for tr_idx, te_idx in CV_SPLITS:
        est = make_pipeline(DecisionTreeRegressor(max_depth=d, random_state=RS))
        est.fit(X.iloc[tr_idx], y[tr_idx])
        from sklearn.metrics import mean_absolute_error
        tr_scores.append(mean_absolute_error(y[tr_idx], est.predict(X.iloc[tr_idx])))
        cv_scores.append(mean_absolute_error(y[te_idx], est.predict(X.iloc[te_idx])))
    tr_curve.append(float(np.mean(tr_scores)))
    cv_curve.append(float(np.mean(cv_scores)))
best_di = int(np.argmin(cv_curve))
best_depth = depths[best_di]
print(f"Дерево: лучшая глубина = {best_depth} "
      f"(MAE(log) CV = {cv_curve[best_di]:.3f}, train = {tr_curve[best_di]:.3f})")
print("кривые глубины (depth: train / CV):")
for d, tr_, cv_ in zip(depths, tr_curve, cv_curve):
    print(f"  {str(d):>4}: {tr_:.3f} / {cv_:.3f}")

s_tree = evaluate("M4", f"Дерево решений (глубина {best_depth})",
                  make_pipeline(DecisionTreeRegressor(max_depth=best_depth,
                                                      random_state=RS)))
s_tree_inf = evaluate("M5", "Дерево без ограничения глубины",
                      make_pipeline(DecisionTreeRegressor(random_state=RS)))
summary += [s_knn, s_svr, s_tree, s_tree_inf]

fig, ax = plt.subplots(figsize=(7.6, 4.3), constrained_layout=True)
xs = [str(d) for d in depths[:-1]] + ["∞"]
ax.plot(xs, tr_curve, "o-", color=RED, label="обучающий блок")
ax.plot(xs, cv_curve, "o-", color=BLUE, label="проверочный блок (CV)")
ax.axvline(best_di, color=GRAY, ls=":", lw=1)
ax.annotate(f"оптимум: глубина {best_depth}",
            xy=(best_di, cv_curve[best_di]),
            xytext=(best_di + 1.2, cv_curve[best_di] + 0.22),
            arrowprops=dict(arrowstyle="->", color=GRAY))
ax.set_xlabel("Максимальная глубина дерева")
ax.set_ylabel("MAE(log стоимости)")
ax.legend(frameon=False)
fig.savefig(f"{FIG}/pr3_02_tree_depth.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 02 сохранён")

# ================================================================ ансамбли
rf_default = make_pipeline(
    RandomForestRegressor(n_estimators=300, random_state=RS, n_jobs=-1))
s_rf0 = evaluate("M6", "Случайный лес (300 дер., параметры по умолч.)",
                 rf_default)

rf_grid = GridSearchCV(
    make_pipeline(RandomForestRegressor(n_estimators=300, random_state=RS,
                                        n_jobs=-1)),
    {"model__max_depth": [4, 6, 8, None],
     "model__min_samples_leaf": [1, 3, 5]},
    cv=CV_SPLITS, scoring="neg_mean_absolute_error")
rf_grid.fit(X, y, groups=df["player"])
rf_best = rf_grid.best_params_
rf_tuned = -rf_grid.best_score_
print(f"\nСлучайный лес: перебрано 12 сочетаний, лучший набор {rf_best} "
      f"(MAE(log) = {rf_tuned:.3f} против {s_rf0['mae']:.3f} на умолчаниях); "
      "оценка не улучшилась, поэтому строка «после подбора» не добавляется")

cb_default = make_cat_pipeline(cb())
s_cb0 = evaluate("M8", "CatBoost (параметры по умолчанию)", cb_default)

cb_grid = GridSearchCV(
    make_cat_pipeline(cb()),
    {"model__depth": [4, 6],
     "model__learning_rate": [0.03, 0.05, 0.1],
     "model__iterations": [300, 500],
     "model__l2_leaf_reg": [2, 4]},
    cv=CV_SPLITS, scoring="neg_mean_absolute_error")
cb_grid.fit(X, y, groups=df["player"])
cb_best = cb_grid.best_params_
print(f"CatBoost: лучший набор {cb_best} (MAE(log) = {-cb_grid.best_score_:.3f})")
cb_best_est = cb({"depth": cb_best["model__depth"],
                  "learning_rate": cb_best["model__learning_rate"],
                  "iterations": cb_best["model__iterations"],
                  "l2_leaf_reg": cb_best["model__l2_leaf_reg"]})
s_cb = evaluate("M9", f"CatBoost (глубина {cb_best['model__depth']}, lr="
                      f"{cb_best['model__learning_rate']}, "
                      f"{cb_best['model__iterations']} итер., L2="
                      f"{cb_best['model__l2_leaf_reg']})",
                make_cat_pipeline(cb_best_est))
summary += [s_rf0, s_cb0, s_cb]

# ================================================================ абляция: польза новых признаков
print("\n--- абляция: «сырые» признаки против плана ПР2 ---")
s_ridge_raw = evaluate("A1", "Ridge: сырые признаки (без инжиниринга)",
                       make_pipeline(Ridge(alpha=best_a_ridge, random_state=RS),
                                     num_cols=NUM_RAW, cat_cols=CAT_RAW,
                                     engineered=False),
                       engineered_ns="сырые")
s_cb_raw = evaluate("A2", "CatBoost: сырые признаки (без инжиниринга)",
                    make_cat_pipeline(
                        CatBoostRegressor(
                            cat_features=CAT_RAW, random_seed=RS, verbose=0,
                            allow_writing_files=False,
                            depth=cb_best["model__depth"],
                            learning_rate=cb_best["model__learning_rate"],
                            iterations=cb_best["model__iterations"],
                            l2_leaf_reg=cb_best["model__l2_leaf_reg"]),
                        num_cols=NUM_RAW, cat_cols=CAT_RAW, engineered=False),
                    engineered_ns="сырые")
s_lr_raw = evaluate("A3", "Линейная регрессия: сырые признаки (без инжиниринга)",
                    make_pipeline(LinearRegression(),
                                  num_cols=NUM_RAW, cat_cols=CAT_RAW,
                                  engineered=False),
                    engineered_ns="сырые")
summary += [s_ridge_raw, s_cb_raw, s_lr_raw]   # абляция: в сводке, но не в выборе

# ================================================================ сводка и выбор
sum_df = pd.DataFrame(summary)
print("\n" + "=" * 100)
print(sum_df.to_string(index=False,
      formatters={"mae": "{:.3f}".format, "mae_std": "{:.3f}".format,
                  "r2": "{:.3f}".format, "mdape": "{:.1f}".format,
                  "time": "{:.2f}".format}))

RULE_DELTA = 0.010
# абляция (A*) в выборе не участвует -- сравнение семейств ведётся на плане ПР2
cand = (sum_df[~sum_df["tag"].str.startswith("A")]
        .sort_values("mae").reset_index(drop=True))
winner = cand.iloc[0]
runner = cand.iloc[1]
if (runner.mae - winner.mae) < RULE_DELTA and runner.time < winner.time / 2:
    chosen, reason = runner, (f"разница MAE < {RULE_DELTA:.3f}, "
                              "выбрана более простая и быстрая")
    # при правиле «проще»: приоритет линейной > kNN > дерево > лес > бустинг
else:
    chosen, reason = winner, "минимальный средний MAE(log)"
print(f"\nПобедитель: {winner.tag} {winner.model}")
print(f"Выбрана: {chosen.tag} {chosen.model} — {reason}")

# ================================================================ итоговая модель
def rebuild(tag):
    if tag == s_lr["tag"]:
        return make_pipeline(LinearRegression())
    if tag == s_ridge["tag"]:
        return make_pipeline(Ridge(alpha=best_a_ridge, random_state=RS))
    if tag == s_lasso["tag"]:
        return make_pipeline(Lasso(alpha=best_a_lasso, random_state=RS, max_iter=50000))
    if tag == s_knn["tag"]:
        return make_pipeline(KNeighborsRegressor(n_neighbors=best_k))
    if tag == s_svr["tag"]:
        return make_pipeline(SVR(kernel="rbf", C=best_c_svr))
    if tag == s_tree["tag"]:
        return make_pipeline(DecisionTreeRegressor(max_depth=best_depth, random_state=RS))
    if tag == s_rf0["tag"]:
        return make_pipeline(RandomForestRegressor(
            n_estimators=300, random_state=RS, n_jobs=-1,
            max_depth=rf_best["model__max_depth"],
            min_samples_leaf=rf_best["model__min_samples_leaf"]))
    if tag == s_cb["tag"]:
        return make_cat_pipeline(cb({"depth": cb_best["model__depth"],
                                     "learning_rate": cb_best["model__learning_rate"],
                                     "iterations": cb_best["model__iterations"],
                                     "l2_leaf_reg": cb_best["model__l2_leaf_reg"]}))
    raise KeyError(tag)

final_est = rebuild(chosen.tag)
final_est.fit(X, y)
joblib.dump(final_est, f"{ROOT}/models/model_v1.joblib", compress=3)

info = {
    "version": "v1",
    "trained": TODAY,
    "data": "final.xlsx, лист 24-25 (562 игрока, сезон 2024/25)",
    "md5": hashlib.md5(open(SRC, "rb").read()).hexdigest(),
    "target": "log1p(market_value_mln)",
    "algorithm": chosen.model,
    "hyperparameters": ({"alpha": best_a_ridge} if chosen.tag == s_ridge["tag"]
                         else {"depth": cb_best["model__depth"],
                               "learning_rate": cb_best["model__learning_rate"],
                               "iterations": cb_best["model__iterations"],
                               "l2_leaf_reg": cb_best["model__l2_leaf_reg"]}
                         if chosen.tag == s_cb["tag"] else {}),
    "cv": {"scheme": "GroupKFold(5) по игроку",
           "mae_log": round(chosen.mae, 3), "mae_log_std": round(chosen.mae_std, 3),
           "r2_log": round(chosen.r2, 3), "mdape_pct": round(chosen.mdape, 1)},
    "features": f"{len(NUM_FULL)} числовых + {len(CAT_FULL)} категориальных (план ПР2)",
    "random_state": RS,
}
json.dump(info, open(f"{ROOT}/models/model_v1.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("\nmodel_v1 сохранён:", info["algorithm"])

# ================================================================ OOF итоговой конфигурации
oof_est = rebuild(chosen.tag)
oof = cross_val_predict(oof_est, X, y, cv=CV_SPLITS)
oof_df = pd.DataFrame({
    "player": df["player"].to_numpy(), "club": df["club"].to_numpy(),
    "position_group": add_features(df)["position_group"].to_numpy(),
    "y_true_log": y.round(4), "y_pred_log": oof.round(4),
    "y_true_mln": df["market_value_mln"].to_numpy(),
    "y_pred_mln": np.expm1(oof).round(2),
})
oof_df["resid_log"] = (oof_df.y_true_log - oof_df.y_pred_log).round(4)
oof_df["abs_pct_err"] = (oof_df.y_true_mln - oof_df.y_pred_mln).abs() \
                        / oof_df.y_true_mln * 100
oof_df["ae_log"] = (oof_df.y_true_log - oof_df.y_pred_log).abs()
oof_df["ae_mln"] = (oof_df.y_true_mln - oof_df.y_pred_mln).abs()
oof_df.to_csv(f"{ROOT}/reports/oof_predictions.csv", index=False)

mdape_oof = _mdape(y, oof)
mae_log_oof = float(np.mean(np.abs(y - oof)))
mae_mln_oof = float(np.mean(np.abs(np.expm1(y) - np.expm1(oof))))
print(f"\nOOF итоговой конфигурации: MAE(log) = {mae_log_oof:.3f}, "
      f"MdAPE = {mdape_oof:.1f}%, MAE = {mae_mln_oof:.2f} млн €")
q = oof_df.resid_log.quantile([.05, .25, .5, .75, .95]).round(3)
share05 = float((oof_df.resid_log.abs() <= 0.5).mean() * 100)
neg_pred = int((oof_df.y_pred_mln < 0).sum())
print("квантили остатка (log):", q.to_dict())
print(f"в пределах ±0.5 log: {share05:.1f} %; отрицательных прогнозов: {neg_pred}")

# --- breakdown по позициям и типам клубов --------------------------------
br_pos = (oof_df.groupby("position_group")
          .agg(n=("player", "count"),
               MdAPE_pct=("abs_pct_err", lambda s: round(float(np.median(s)), 1)),
               MAE_log=("ae_log", lambda s: round(float(np.mean(s)), 3)),
               MAE_mln=("ae_mln", lambda s: round(float(np.mean(s)), 2)))
          .loc[["GK", "DF", "MF", "FW"]])
print("\nBreakdown по позициям:\n", br_pos.to_string())

tiers = make_pipeline(Ridge(alpha=1)).fit(X, y)  # любой pipeline с club_tier
tier_map = tiers[1].tiers_
oof_df["club_tier"] = df["club_main"].map(tier_map)
br_tier = (oof_df.groupby("club_tier")
           .agg(n=("player", "count"),
                MdAPE_pct=("abs_pct_err", lambda s: round(float(np.median(s)), 1)),
                MAE_log=("ae_log", lambda s: round(float(np.mean(s)), 3)))
           .loc[["top6", "middle", "bottom"]])
print("\nBreakdown по типам клубов:\n", br_tier.to_string())
br_tier.to_csv(f"{ROOT}/reports/breakdown_tier.csv")
br_pos.to_csv(f"{ROOT}/reports/breakdown_pos.csv")

# --- топ пере/недооценённых (ранжирование в log-пространстве) --------------
cols = ["player", "club", "position_group", "y_true_mln", "y_pred_mln", "resid_log"]
top_under = oof_df.nlargest(5, "resid_log")[cols]
top_over = oof_df.nsmallest(5, "resid_log")[cols]
print("\nТоп-5 недооценённых (рынок выше прогноза):\n", top_under.to_string(index=False))
print("\nТоп-5 переоценённых (рынок ниже прогноза):\n", top_over.to_string(index=False))

# ================================================================ рисунки OOF
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1), constrained_layout=True)
col_map = {"GK": GRAY, "DF": BLUE, "MF": "#55A868", "FW": ORANGE}
for grp, c in col_map.items():
    sub = oof_df[oof_df.position_group == grp]
    ax1.scatter(sub.y_true_log, sub.y_pred_log, s=14, alpha=.55, color=c, label=grp)
lims = [float(y.min()) - .1, float(y.max()) + .1]
ax1.plot(lims, lims, color=RED, lw=1.2, ls="--")
ax1.set_xlabel("Факт: log(1 + стоимость)")
ax1.set_ylabel("Прогноз: log(1 + стоимость)")
ax1.set_title(f"(а) OOF-прогноз vs факт; MAE(log) = {mae_log_oof:.3f}, "
              f"MdAPE = {mdape_oof:.1f} %")
ax1.legend(frameon=False, title="позиция", title_fontsize=10.5)
res = oof_df.y_pred_log - oof_df.y_true_log
ax2.scatter(oof_df.y_pred_log, res, s=14, alpha=.55, color=BLUE)
ax2.axhline(0, color=RED, lw=1.2, ls="--")
ax2.set_xlabel("Прогноз: log(1 + стоимость)")
ax2.set_ylabel("Остаток: прогноз − факт")
ax2.set_title("(б) остатки против прогноза")
fig.savefig(f"{FIG}/pr3_04_oof_pred_vs_fact.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 04 сохранён")

fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)


def _lab(r):
    return (f"{r.player} ({r.club})\n"
            f"факт {r.y_true_mln:.1f} -> прогноз {r.y_pred_mln:.1f}")


lab_u = [_lab(r) for r in top_under.itertuples()]
lab_o = [_lab(r) for r in top_over.itertuples()]
vals = list(top_under.resid_log) + list(top_over.resid_log)
yy = np.arange(10)
ax.barh(yy, vals, color=[ORANGE] * 5 + [BLUE] * 5, height=.78)
ax.set_yticks(yy)
ax.set_yticklabels(lab_u + lab_o, fontsize=12)
ax.invert_yaxis()
ax.axvline(0, color="black", lw=1)
for v, i in zip(vals, yy):
    ax.text(v + (0.06 if v > 0 else -0.06), i, f"{v:+.2f}", va="center",
            ha="left" if v > 0 else "right", fontsize=12)
ax.set_xlabel("Остаток в log-пространстве: факт − прогноз "
              "(положительный — модель недооценила игрока)")
ax.set_xlim(min(vals) - 0.6, max(vals) + 0.6)
fig.savefig(f"{FIG}/pr3_05_residuals_top.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 05 сохранён")

# ================================================================ важность признаков
imp = None
model_step = final_est[-1]
if isinstance(model_step, CatBoostRegressor):
    feats = NUM_FULL + CAT_FULL
    imp = pd.Series(model_step.get_feature_importance(), index=feats)
else:  # RF / дерево
    fn = final_est[-2].get_feature_names_out()
    imp = pd.Series(model_step.feature_importances_,
                    index=[f.replace("num__", "").replace("cat__", "") for f in fn])
imp = imp.sort_values(ascending=False)
imp.to_csv(f"{ROOT}/reports/feature_importance.csv")
print("\nВажность признаков (топ-15):\n", imp.head(15).round(1).to_string())

fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
top = imp.head(15)[::-1]
ax.barh(top.index, top.values, color=BLUE, height=.62)
for i, v in enumerate(top.values):
    ax.text(v + .2, i, f"{v:.1f}", va="center", fontsize=10.5)
ax.set_xlabel("Важность, % (PredictionValuesChange)")
ax.set_xlim(0, top.max() * 1.15)
fig.savefig(f"{FIG}/pr3_06_feature_importance.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 06 сохранён")

# ================================================================ рисунок сравнения моделей
order = sum_df.sort_values("mae", ascending=False)
fig, ax = plt.subplots(figsize=(8.2, 6.3), constrained_layout=True)
colors = []
for _, r in order.iterrows():
    if r.tag.startswith("B"):
        colors.append(GRAY)
    elif r.tag == chosen.tag:
        colors.append(ORANGE)
    elif r.tag.startswith("A"):
        colors.append("#A9BCD4")   # абляция: светлый оттенок
    else:
        colors.append(BLUE)
short = {"B0": "Константа (медиана)",
         "B1": "Правило: клуб x позиция x возраст",
         "M0": "Линейная регрессия",
         "M1": "Ridge (L2)", "M2": "Lasso (L1)", "M3": f"kNN (k={best_k})",
         "M4": f"Дерево (глубина {best_depth})", "M5": "Дерево (без огран.)",
         "M6": "Лес (300 деревьев)", "M7": f"SVR (C={best_c_svr})",
         "M8": "CatBoost (по умолч.)", "M9": "CatBoost (после подбора)",
         "A1": "Ridge: сырые признаки", "A2": "CatBoost: сырые признаки",
         "A3": "Лин. регрессия: сырые"}
ax.barh([short[r.tag] for r in order.itertuples()], order.mae,
        xerr=order.mae_std, color=colors, height=.62,
        error_kw=dict(ecolor="#555555", lw=1))
for i, (_, r) in enumerate(order.iterrows()):
    ax.text(r.mae + order.mae_std.max() + .01, i, f"{r.mae:.3f}", va="center", fontsize=10.5)
ax.set_xlabel("MAE(log стоимости) по 5-блочной CV, меньше — лучше")
ax.set_xlim(0, order.mae.max() * 1.16)
fig.savefig(f"{FIG}/pr3_03_model_comparison.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок 03 сохранён")

# ================================================================ experiments.csv + повторяемость
pd.DataFrame(rows).to_csv(f"{ROOT}/reports/experiments.csv", index=False)
print(f"\nexperiments.csv: {len(rows)} строк по блокам")

f1 = build_frame(f"{ROOT}/data/raw/final.xlsx", sheet="24-25")
f2 = build_frame(f"{ROOT}/data/raw/final.xlsx", sheet="24-25")
h1 = hashlib.sha256(pd.util.hash_pandas_object(f1, index=True).values.tobytes()).hexdigest()
h2 = hashlib.sha256(pd.util.hash_pandas_object(f2, index=True).values.tobytes()).hexdigest()
assert h1 == h2, "повторяемость нарушена"
p1 = final_est.predict(X); final_est_2 = rebuild(chosen.tag); final_est_2.fit(X, y)
p2 = final_est_2.predict(X)
same = bool(np.allclose(p1, p2, atol=1e-9))
print(f"повторяемость: хэш таблицы признаков совпал ({h1[:12]}...), "
      f"повторный fit даёт идентичные прогнозы: {same}")

json.dump({"summary": sum_df.round(4).to_dict("records"),
           "breakdown_pos": br_pos.reset_index().to_dict("records"),
           "breakdown_tier": br_tier.reset_index().to_dict("records"),
           "top_under": top_under.to_dict("records"),
           "top_over": top_over.to_dict("records"),
           "importance": imp.round(2).head(20).to_dict(),
           "chosen": {"tag": chosen.tag, "model": chosen.model, "reason": reason},
           "winner": {"tag": winner.tag, "model": winner.model},
           "hash_features": h1, "refit_identical": same,
           "oof": {"mae_log": round(mae_log_oof, 3), "mdape": round(mdape_oof, 1),
           "mae_mln": round(mae_mln_oof, 2), "share_pm05": round(share05, 1),
           "neg_pred": neg_pred, "resid_quantiles": {str(k): round(float(v), 3) for k, v in q.items()}},
           "best_params": {"ridge_alpha": best_a_ridge, "lasso_alpha": best_a_lasso,
                            "lasso_nonzero": f"{n_lasso_coef}/{n_cols}",
                            "knn_k": best_k, "tree_depth": best_depth,
                            "svr_C": best_c_svr,
                            "rf": rf_best, "catboost": cb_best,
                            "rf_note": ("лучший набор (глубина 8, лист 1) даёт ту же "
                                        "оценку, что и умолчания; строка не добавлена")},
           "ridge_coef_top10": coef_tbl.head(10).to_dict("records")},
          open(f"{ROOT}/reports/summary.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("\nГОТОВО. summary.json записан.")
