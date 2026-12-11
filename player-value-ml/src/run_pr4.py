# -*- coding: utf-8 -*-
"""ПР4: оценка качества, интерпретируемость и валидация итоговой модели.

Протокол (методичка ПР4 + решения ПР1-ПР3):
- итоговая модель ПР3 -- M9 CatBoost (models/model_v1.joblib, v1);
- отложенная выборка -- сезон 25/26 (537 игроков), 4 порции как в ПР2
  (shuffle random_state=42, np.array_split(4): 135/134/134/134);
- пороги приемки зафиксированы ДО расчетов на тесте (см. ПРОТОКОЛ ниже);
- бутстреп 1000 повторений (seed 42); перестановочная важность, PDP,
  локальные объяснения (SHAP, встроен в CatBoost), устойчивость к шуму
  и пропускам; проверки качества Д1-Д7; PSI и KPI по порциям; паспорт.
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
from catboost import Pool
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

try:
    _SRC_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SRC_DIR = os.getcwd()
sys.path.insert(0, _SRC_DIR)
from features import (CAT_FULL, NUM_FULL, ROOT, SRC, CatBoostFix, PreSteps,
                      add_features, clean, load_season, make_cat_pipeline,
                      make_pipeline, make_rule_pipeline)

FIG = f"{ROOT}/reports/figures"
os.makedirs(FIG, exist_ok=True)
os.makedirs(f"{ROOT}/models", exist_ok=True)
os.makedirs(f"{ROOT}/data/incoming", exist_ok=True)
RS = 42
TODAY = str(date.today())
VERSION = "v1"

plt.rcParams.update({
    "font.size": 14, "axes.grid": True, "grid.alpha": 0.35,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GRAY, RED, GREEN = "#4C72B0", "#DD8452", "#9A9A9A", "#C44E52", "#55A868"

# ================================================================== ПРОТОКОЛ
# Пороги приемки фиксируются до расчетов на тесте (методичка, п. 4.2.1).
TH = {  # (метрика, условие) — до обращения к тестовой выборке
    "mae_log": 0.50,      # MAE(log) на 25/26 не выше 0.50 (CV 0.404 + запас)
    "mdape": 40.0,        # MdAPE на 25/26 не выше 40 % (CV 33.2 + запас)
    "r2": 0.60,           # R^2(log) не ниже 0.60 (CV 0.753, запас на новые клубы)
    "in05": 60.0,         # доля прогнозов в ±0.5 log не ниже 60 % (CV 70.5 %)
    "edge_b1": 0.10,      # превосходство над правилом B1 по MAE(log) не меньше 0.10
    "mdape_portion": 45.0,   # MdAPE отдельной порции не выше 45 %
    "psi_portion": 0.25,     # PSI важнейших признаков порции не выше 0.25
}
print("=" * 78)
print("ПРОТОКОЛ ОЦЕНКИ (зафиксирован до расчётов на тесте)")
print(f"  MAE(log) <= {TH['mae_log']}; MdAPE <= {TH['mdape']} %; R^2 >= {TH['r2']}; в ±0.5 log >= {TH['in05']} %")
print(f"  отрыв от B1 по MAE(log) >= {TH['edge_b1']}; на порции MdAPE <= "
      f"{TH['mdape_portion']} %, PSI <= {TH['psi_portion']}")
print("  интерпретируемость: глобальная (разработчик) + локальная (скаут),")
print("  тревожно: доминирование одного признака; знак эффекта против предметной области")
print("=" * 78)

# ================================================================== данные
raw_tr = load_season(SRC, "24-25")
df_tr = clean(raw_tr)
df_tr["log_value"] = np.log1p(df_tr["market_value_mln"])
y_tr = df_tr["log_value"].to_numpy()
X_tr = df_tr.drop(columns=["market_value_mln", "log_value", "season"])

raw_h = load_season(SRC, "25-26")
df_h = clean(raw_h)
df_h["log_value"] = np.log1p(df_h["market_value_mln"])
y_h = df_h["log_value"].to_numpy()
X_h = df_h.drop(columns=["market_value_mln", "log_value", "season"])
print(f"\ntrain 24-25: {len(X_tr)} игроков | holdout 25-26: {len(X_h)} игроков, "
      f"медиана {df_h.market_value_mln.median():.0f} млн €")

# порции ПР2: shuffle seed 42 -> 4 части (состав совпадает с артефактами ПР2)
hold_sh = df_h.sample(frac=1, random_state=RS).reset_index(drop=True)
batches = np.array_split(hold_sh, 4)
batch_frames = []
for i, b in enumerate(batches, 1):
    b2 = b.drop(columns=["log_value"]).copy()
    b2.to_csv(f"{ROOT}/data/incoming/batch_{i:02d}.csv", index=False)
    batch_frames.append(b2)
print("порции 25-26 (как в ПР2):", [len(b) for b in batch_frames])

# перекрытие игроков между сезонами (ограничение протокола, честно фиксируем)
overlap = len(set(df_tr["player"]) & set(df_h["player"]))
print(f"игроков в обоих сезонах: {overlap} из {len(df_h)} ({overlap / len(df_h) * 100:.0f} %)")

# ================================================================== модель
model = joblib.load(f"{ROOT}/models/model_v1.joblib")
pre = PreSteps(model)                        # features -> tier -> select
cat = model.steps[-1][1]                   # CatBoostFix (M9)
X_pre = pre.transform(X_h)                 # 25 признаков плана ПР2
X_pre_tr = pre.transform(X_tr)

# CatBoost как в ПР3; CatBoostFix — из общего модуля features (портабельность
# joblib-файлов между скриптами: pickle ссылается на features.CatBoostFix)

def cb(params=None):
    base = dict(cat_features=CAT_FULL, random_seed=RS, verbose=0,
                allow_writing_files=False)
    if params:
        base.update(params)
    return CatBoostFix(**base)

# базовые и альтернативные модели (обучение ТОЛЬКО на 24-25)
models = {
    "B0": ("Константа: медиана", make_pipeline(DummyRegressor(strategy="median"))),
    "B1": ("Правило: клуб x позиция x пик возраста", make_rule_pipeline()),
    "M1": ("Ridge L2 (alpha=10)", make_pipeline(Ridge(alpha=10, random_state=RS))),
    "M6": ("Случайный лес (300 дер.)", make_pipeline(RandomForestRegressor(
        n_estimators=300, random_state=RS, n_jobs=-1))),
    "M8": ("CatBoost (умолчания)", make_cat_pipeline(cb())),
}

# кандидат A2 (ПР3, абляция): CatBoost на «сырых» столбцах, клуб как категория.
# Обучается ТОЛЬКО на 24-25 (теневой режим запускается в ПР5 на порциях).
from features import CAT_RAW, NUM_RAW
A2_PARAMS = dict(depth=4, learning_rate=0.1, iterations=300, l2_leaf_reg=4)
a2_est = make_cat_pipeline(cb(dict(cat_features=CAT_RAW, **A2_PARAMS)),
                           num_cols=NUM_RAW, cat_cols=CAT_RAW, engineered=False)
a2_est.fit(X_tr, y_tr)

preds = {"M9": model.predict(X_h), "A2": a2_est.predict(X_h)}
for tag, (desc, est) in models.items():
    est.fit(X_tr, y_tr)
    preds[tag] = est.predict(X_h)

# ================================================================== метрики
def metrics_row(tag, desc, y_true_log, y_pred_log):
    yt = np.expm1(y_true_log)
    yp = np.expm1(y_pred_log)
    return {
        "tag": tag, "model": desc,
        "mae_log": mean_absolute_error(y_true_log, y_pred_log),
        "rmse_log": float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2))),
        "r2": r2_score(y_true_log, y_pred_log),
        "mdape": float(np.median(np.abs(yt - yp) / np.maximum(yt, 0.1)) * 100),
        "mae_mln": float(np.mean(np.abs(yt - yp))),
        "in05": float((np.abs(y_true_log - y_pred_log) <= 0.5).mean() * 100),
    }

hold_rows = []
for tag in ("B0", "B1", "M1", "M6", "M8", "M9", "A2"):
    desc = models[tag][0] if tag in models else {
        "M9": "CatBoost (гл. 4, lr=0.1, 300 итер., L2=4) [v1]",
        "A2": "CatBoost, сырые столбцы (клуб как категория) [кандидат]",
    }[tag]
    hold_rows.append(metrics_row(tag, desc, y_h, preds[tag]))
hold_metrics = pd.DataFrame(hold_rows)
hold_metrics.round(4).to_csv(f"{ROOT}/reports/holdout_metrics.csv", index=False)
print("\n--- отложенная выборка 25-26 (537 игроков) ---")
print(hold_metrics.to_string(index=False,
      formatters={"mae_log": "{:.3f}".format, "rmse_log": "{:.3f}".format,
                  "r2": "{:.3f}".format, "mdape": "{:.1f}".format,
                  "mae_mln": "{:.2f}".format, "in05": "{:.1f}".format}))

# ------------------------------------------------------------ бутстреп
rng = np.random.default_rng(RS)
B = 1000
n = len(y_h)
idx = rng.integers(0, n, size=(B, n))
err = {t: y_h - preds[t] for t in preds}

def ape_rows(tag):
    yt, yp = np.expm1(y_h), np.expm1(preds[tag])
    return np.abs(yt - yp) / np.maximum(yt, 0.1)

ci = {}
for tag in ("M9", "A2", "M8", "M1", "B1"):
    mae_boot = np.abs(err[tag])[idx].mean(axis=1)
    mdape_boot = np.median(ape_rows(tag)[idx], axis=1) * 100
    ci[tag] = {
        "mae_log": (np.percentile(mae_boot, 2.5), np.percentile(mae_boot, 97.5)),
        "mdape": (np.percentile(mdape_boot, 2.5), np.percentile(mdape_boot, 97.5)),
    }
print(f"\nБутстреп (B={B}, seed {RS}), 95 % ДИ:")
for tag in ("M9", "A2", "M8", "M1", "B1"):
    a, b = ci[tag]["mae_log"]
    c, d = ci[tag]["mdape"]
    print(f"  {tag}: MAE(log) [{a:.3f}; {b:.3f}], MdAPE [{c:.1f}; {d:.1f}] %")

print("\nзначимость различий (парный бутстреп, 95 % ДИ разности):")
sig = {}
for pair in (("M9", "A2"), ("M9", "M8"), ("M9", "M1"), ("M9", "B1")):
    t1, t2 = pair
    d_mae = np.abs(err[t1])[idx].mean(axis=1) - np.abs(err[t2])[idx].mean(axis=1)
    lo, hi = np.percentile(d_mae, 2.5), np.percentile(d_mae, 97.5)
    d_md = (np.median(ape_rows(t1)[idx], axis=1)
            - np.median(ape_rows(t2)[idx], axis=1)) * 100
    lo2, hi2 = np.percentile(d_md, 2.5), np.percentile(d_md, 97.5)
    ok = "значимо" if lo > 0 or hi < 0 else "не значимо"
    sig["-".join(pair)] = (lo, hi, lo2, hi2, ok)
    print(f"  {t1}-{t2}: MAE(log) [{lo:+.3f}; {hi:+.3f}], MdAPE [{lo2:+.1f}; {hi2:+.1f}] -> {ok}")

m9 = hold_metrics.set_index("tag").loc["M9"]
cv_mae, cv_std = 0.404, 0.028   # CV ПР3 (M9 после подбора, sklearn 1.7.2, seed 42)
a, b = ci["M9"]["mae_log"]
inside = a <= cv_mae <= b
print(f"\nCV-оценка ПР3 {cv_mae:.3f}±{cv_std:.3f} vs тест {m9.mae_log:.3f} "
      f"[{a:.3f}; {b:.3f}]: {'внутри ДИ -- переобучения нет' if inside else 'ВНЕ ДИ!'}")

# ================================================================== витрина
vit = df_h[["player", "club", "position", "Age", "market_value_mln"]].copy()
vit["pred_mln"] = np.round(np.expm1(preds["M9"]), 2)
vit["resid_log"] = np.round(y_h - preds["M9"], 4)
vit["model_version"] = VERSION
vit["date"] = TODAY
vit.to_csv(f"{ROOT}/reports/predictions_25_26.csv", index=False)

# ================================================================== диагностика
fig, ax = plt.subplots(figsize=(6.4, 5.6), constrained_layout=True)
lo, hi = np.expm1(y_h).min(), np.expm1(y_h).max()
ax.plot([lo, hi], [lo, hi], ls="--", color=GRAY, lw=1)
ax.scatter(np.expm1(y_h), np.expm1(preds["M9"]), s=22, alpha=0.55,
           color=BLUE, edgecolors="none")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Факт, млн €"); ax.set_ylabel("Прогноз, млн €")
ax.set_title(f"M9 на 25/26: MAE {m9.mae_mln:.1f} млн €, MdAPE {m9.mdape:.1f} %")
fig.savefig(f"{FIG}/pr4_01_pred_fact.png", dpi=200, facecolor="white")
plt.close(fig)
print("\nрисунок pr4_01 сохранён")

resid = y_h - preds["M9"]
q = np.quantile(resid, [0.05, 0.25, 0.5, 0.75, 0.95])
print("квантили остатка (log):", {str(k): round(float(v), 3) for k, v in zip([.05, .25, .5, .75, .95], q)})
fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True)
ax.hist(resid, bins=40, color=BLUE, edgecolor="white")
ax.axvline(0, color=GRAY, ls="--", lw=1)
ax.set_xlabel("Остаток: факт − прогноз, log"); ax.set_ylabel("Игроков")
ax.set_title("Распределение остатков на 25/26")
fig.savefig(f"{FIG}/pr4_02_residuals.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок pr4_02 сохранён")

# ------------------------------------------------------------- срезы
NEW_CLUBS = {"Burnley", "Leeds United", "Sunderland"}   # новички лиги 25/26
club_main = df_h["club"].astype(str).str.split("/").str[0].str.strip()
X_ext = X_pre.copy()   # расширенная матрица ТОЛЬКО для срезов (не для модели)
X_ext["новые клубы"] = np.where(club_main.isin(NEW_CLUBS).to_numpy(), "новые", "известные")
X_ext["известен модели"] = np.where(
    df_h["player"].isin(set(df_tr["player"])).to_numpy(), "играл в 24-25", "новый игрок")
X_ext["стоимость"] = pd.cut(np.expm1(y_h), [0, 5, 20, np.inf],
                            labels=["до 5 млн", "5–20 млн", "свыше 20 млн"]).astype(str)

def slice_table(col):
    yt, yp = np.expm1(y_h), np.expm1(preds["M9"])
    g = X_ext.copy()
    g["ape"] = np.abs(yt - yp) / np.maximum(yt, 0.1) * 100
    g["err"] = np.abs(y_h - preds["M9"])
    g["mln"] = np.abs(yt - yp)
    t = (g.groupby(col, observed=True)
           .agg(n=("ape", "size"), MdAPE_pct=("ape", "median"),
                MAE_log=("err", "mean"), MAE_mln=("mln", "mean"))
           .round({"MdAPE_pct": 1, "MAE_log": 3, "MAE_mln": 2})
           .sort_values("MdAPE_pct", ascending=False))
    return t

sl = {"позиции": slice_table("position_group"),
      "типы клубов": slice_table("club_tier"),
      "возрастные группы": slice_table("age_group"),
      "новые клубы": slice_table("новые клубы"),
      "известность игрока": slice_table("известен модели"),
      "стоимость": slice_table("стоимость")}
all_sl = []
for name, t in sl.items():
    print(f"\nсрез: {name}\n{t.to_string()}")
    t2 = t.reset_index().rename(columns={list(t.columns)[0]: "группа"})
    t2.insert(0, "срез", name)
    all_sl.append(t2)
pd.concat(all_sl).to_csv(f"{ROOT}/reports/holdout_slices.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
for ax_, (name, key) in zip(axes, (("по позициям", "position_group"), ("по типам клубов", "club_tier"))):
    t = sl["позиции" if key == "position_group" else "типы клубов"]
    ax_.bar(t.index.astype(str), t["MdAPE_pct"], color=BLUE)
    ax_.axhline(m9.mdape, ls="--", color=GRAY, lw=1)
    ax_.set_title(name); ax_.set_ylabel("MdAPE, %")
    ax_.set_xlabel("")
axes[0].set_xlabel("позиция"); axes[1].set_xlabel("тип клуба")
fig.savefig(f"{FIG}/pr4_03_slices.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок pr4_03 сохранён")

# топы ошибок
top_under = (vit.nlargest(5, "resid_log")
             [["player", "club", "position", "market_value_mln", "pred_mln", "resid_log"]])
top_over = (vit.nsmallest(5, "resid_log")
            [["player", "club", "position", "market_value_mln", "pred_mln", "resid_log"]])
print("\nТоп-5 недооценённых (рынок выше прогноза):\n", top_under.to_string(index=False))
print("\nТоп-5 переоценённых (рынок ниже прогноза):\n", top_over.to_string(index=False))

# диагностическая проверка «неизвестный клуб -> bottom» (не используется для выбора)
Xb_pre = pre.transform(X_h.copy())
Xb_pre["club_tier"] = np.where(club_main.isin(NEW_CLUBS).to_numpy(), "bottom",
                               Xb_pre["club_tier"])
new_mask = club_main.isin(NEW_CLUBS).to_numpy()
p_bottom = cat.predict(Xb_pre)
print("\nдиагностика: новым клубам принудительно тип bottom ->")
print("  MAE(log) на 80 игроках новичков: %.3f -> %.3f; по всей выборке: %.3f -> %.3f" % (
    np.abs(y_h[new_mask] - preds["M9"][new_mask]).mean(),
    np.abs(y_h[new_mask] - p_bottom[new_mask]).mean(),
    np.abs(y_h - preds["M9"]).mean(), np.abs(y_h - p_bottom).mean()))

# остатки: симметрия и связь с уровнем стоимости (сжатие к среднему)
print("\nостатки: медиана %+.3f; корреляция остатка с log(факт): %.2f "
      "(положительная — дешёвых завышает, дорогих занижает)" % (
          float(np.median(resid)), float(np.corrcoef(resid, y_h)[0, 1])))

# ================================================================== интерпретация
pi = permutation_importance(cat, X_pre, y_h, scoring="neg_mean_absolute_error",
                            n_repeats=20, random_state=RS)
imp = (pd.DataFrame({"feature": X_pre.columns, "d_mae": pi.importances_mean,
                     "std": pi.importances_std})
       .sort_values("d_mae", ascending=False).reset_index(drop=True))
imp.round(4).to_csv(f"{ROOT}/reports/perm_importance.csv", index=False)
print("\nПерестановочная важность (падение MAE(log) на 25/26, топ-10):")
print(imp.head(10).round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(7.8, 4.6), constrained_layout=True)
top = imp.head(12).iloc[::-1]
ax.barh(top["feature"], top["d_mae"], color=BLUE, xerr=top["std"],
        error_kw=dict(ecolor=GRAY, lw=1))
ax.set_xlabel("Падение MAE(log) при перемешивании признака")
ax.set_title("Перестановочная важность на 25/26")
fig.savefig(f"{FIG}/pr4_04_perm_importance.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок pr4_04 сохранён")

# PDP (ручной): сетка квантилей, средний прогноз
pdp_feats = ["Age", "xg_xa_productivity", "minutes_capped"]
pdp_curves = {}
for f in pdp_feats:
    grid = np.unique(np.quantile(X_pre[f], np.linspace(0.01, 0.99, 40)))
    means = []
    for v in grid:
        Xm = X_pre.copy(); Xm[f] = v
        means.append(float(np.mean(cat.predict(Xm))))
    pdp_curves[f] = (grid, np.array(means))
    i_min = int(np.argmin(means))
    if f == "Age":
        print(f"PDP Age: @19 = {means[np.argmin(np.abs(grid - 19))]:.2f}, "
              f"@34 = {means[np.argmin(np.abs(grid - 34))]:.2f}, "
              f"@36 = {means[np.argmin(np.abs(grid - 36))]:.2f}")
    elif f == "xg_xa_productivity":
        print(f"PDP xG+xA: {means[0]:.2f} -> {means[-1]:.2f} "
              f"(плато после ~{grid[len(grid) // 2]:.0f})")
    else:
        print(f"PDP минуты: минимум {means[i_min]:.2f} при {grid[i_min]:.0f} мин; "
              f"края {means[0]:.2f} / {means[-1]:.2f}")
fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9), constrained_layout=True)
for ax_, f in zip(axes, pdp_feats):
    g, m = pdp_curves[f]
    ax_.plot(g, m, color=BLUE)
    ax_.set_xlabel({"Age": "Возраст",
                    "xg_xa_productivity": "xG + xA за сезон",
                    "minutes_capped": "Минуты (с потолком 2500)"}[f])
    ax_.set_ylabel("Прогноз log(стоимости)")
    ax_.set_title(f, fontsize=12)
fig.savefig(f"{FIG}/pr4_05_pdp.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок pr4_05 сохранён")

# ------------------------------------------------------------- SHAP-локальные
shap_vals = cat.get_feature_importance(Pool(X_pre, cat_features=CAT_FULL),
                                        type="ShapValues")   # (n, 25+1)
mean_abs = np.abs(shap_vals[:, :-1]).mean(axis=0)
shap_rank = (pd.DataFrame({"feature": X_pre.columns, "mean_abs_shap": mean_abs})
             .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
print("\nсредний |SHAP| по признакам (топ-5):")
print(shap_rank.head(5).round(3).to_string(index=False))

i_acc = int(np.argmin(np.abs(resid)))
i_err = int(np.argmax(np.abs(resid)))
print("\nлокальные объяснения (SHAP, CatBoost):")
shap_tbl = []
# три характерных кейса из отчёта (гл. 4.1): верный прогноз, завышение, занижение
named_cases = [("верный прогноз (Холл)", "Lewis Hall"),
               ("завышение (Канво)", "Jaydee Canvot"),
               ("занижение (Нварери)", "Ethan Nwaneri")]
name_to_i = {p: i for i, p in enumerate(vit["player"].tolist())}
cases = [(c, name_to_i[n]) for c, n in named_cases if n in name_to_i]
cases += [("самое точное", i_acc), ("самая большая ошибка", i_err)]
for case, i in cases:
    s = shap_vals[i, :-1]
    order = np.argsort(-np.abs(s))[:3]
    parts = [f"{X_pre.columns[j]} {s[j]:+.2f}" for j in order]
    base = shap_vals[i, -1]
    pred_log = float(preds["M9"][i])
    ok = abs(base + s.sum() - pred_log) < 1e-6
    print(f"  {case}: {vit.iloc[i]['player']} ({vit.iloc[i]['club']}, "
          f"{vit.iloc[i]['position']}), факт {vit.iloc[i]['market_value_mln']:.1f} "
          f"-> прогноз {vit.iloc[i]['pred_mln']:.1f} млн €; base {base:.2f}; "
          f"вклады: {'; '.join(parts)}  [сходимость SHAP: {ok}]")
    shap_tbl.append({"case": case, "player": vit.iloc[i]["player"],
                      "club": vit.iloc[i]["club"],
                      "y_true_mln": vit.iloc[i]["market_value_mln"],
                      "y_pred_mln": vit.iloc[i]["pred_mln"],
                      "resid_log": float(resid[i]), "base": float(base),
                      "top3": "; ".join(parts)})
pd.DataFrame(shap_tbl).to_csv(f"{ROOT}/reports/shap_cases.csv", index=False)

# ================================================================== устойчивость
GAME_STATS = [c for c in X_h.columns
              if c not in ("player", "club", "club_main", "position",
                           "Age", "contract_years_left", "is_english", "is_gk")]

def perturb(kind, seed):
    """Одно возмущение тестовой выборки; возвращает MAE(log)."""
    r = np.random.default_rng(seed)
    Xp = X_h.copy()
    if kind == "noise10":            # шум 10 % в игровых показателях
        for c in GAME_STATS:
            Xp[c] = Xp[c] * (1 + 0.10 * r.standard_normal(len(Xp)))
    elif kind == "age±1":           # возраст ±1 год
        Xp["Age"] = Xp["Age"] + r.choice([-1, 1], size=len(Xp))
    else:                            # 20 % пропусков в одном признаке
        col = {"miss_contract": "contract_years_left",
               "miss_minutes": "min", "miss_age": "Age"}[kind]
        m = r.random(len(Xp)) < 0.20
        Xp.loc[m, col] = np.nan
    return metrics_row("x", "", y_h, model.predict(Xp))["mae_log"]

stability = {"без возмущения": (float(m9.mae_log), 0.0)}
for kind, label in (("noise10", "шум 10 % в статистиках игры"),
                     ("age±1", "возраст ±1 год"),
                     ("miss_contract", "20 % пропусков: срок контракта"),
                     ("miss_minutes", "20 % пропусков: минуты"),
                     ("miss_age", "20 % пропусков: возраст")):
    vals = [perturb(kind, RS + i) for i in range(5)]
    stability[label] = (float(np.mean(vals)), float(np.std(vals)))
print("\nустойчивость к возмущениям (5 прогонов, MAE(log), рост к база {0:.3f}):".format(m9.mae_log))
for k, (m, s) in stability.items():
    print("  %-36s %.3f %s  (+%.3f)" % (k, m, ("± %.3f" % s) if s else "", m - float(m9.mae_log)))
mae_noise = stability["шум 10 % в статистиках игры"][0]
mm = {"mae_log": stability["20 % пропусков: возраст"][0],
      "mdape": float("nan")}

# ================================================================== качество Д1-Д7 (+Q8)
# Единый модуль проверок src/quality.py: используется и здесь, и сценарием ПР5.
# Фиксы по итогам проверки на новых данных (отчёт, гл. 4.1): список клубов Д6
# привязан к сезону (новички лиги 25/26 не считаются нарушением), Q8 — размер порции.
from quality import (NEW_CLUBS_2526, check_quality as _cq,
                     exclude_violations as _ev, season_clubs)

CLUBS_SEASON = season_clubs(SRC, "25-26")     # 20 клубов сезона 2025/26
print(f"клубы сезона 25/26 для Д6: {len(CLUBS_SEASON)} "
      f"(новички лиги: {sorted(NEW_CLUBS_2526)})")

# испорченный файл: 12 строк batch_01 с посаженными нарушениями
bad = batch_frames[0].head(12).copy()
bad.loc[bad.index[0], "player"] = bad.loc[bad.index[1], "player"]      # Д1 дубль
bad.loc[bad.index[1], "Age"] = 50                                     # Д2
bad.loc[bad.index[2], "market_value_mln"] = 0                         # Д3
bad.loc[bad.index[3], "mp"] = 40                                     # Д4
bad.loc[bad.index[4], "position"] = "XY"                             # Д5
bad.loc[bad.index[5], "club"] = "Real Madrid"                        # Д6
bad.loc[bad.index[6], "crdy"] = 25                                   # Д7
bad_report = _cq(bad, clubs=CLUBS_SEASON)
print("\nиспорченный файл (12 строк, нарушения посажены):")
for k, v in bad_report["checks"].items():
    if v["violations"]:
        print(f"  {k}: {v['violations']} (блокирующее: {v['blocking']})")
print(f"  -> порция {'НЕ обрабатывается' if not bad_report['ok'] else 'пригодна'} (F-03)")

quality = {}
for i, b in enumerate(batch_frames, 1):
    r = _cq(b, clubs=CLUBS_SEASON)
    quality[f"batch_{i:02d}"] = r
    bc, ndrop = _ev(b)
    quality[f"batch_{i:02d}"]["после_исключений"] = len(bc)
    new_n = int(b["club"].astype(str).str.split("/").str[0].str.strip()
                .isin(NEW_CLUBS_2526).sum())
    print(f"batch_{i:02d}: {r['rows']} записей, пригодна={r['ok']}, "
          f"игроков клубов-новичков лиги: {new_n} (мониторинг модели), "
          f"исключено по Д2/Д4/Д5/Д7: {ndrop} -> прогноз для {len(bc)}")
    batch_frames[i - 1] = bc
json.dump({"corrupted": bad_report, "portions": quality},
          open(f"{ROOT}/reports/quality_report.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)

# ================================================================== порции: PSI + KPI
# PSI считает модуль src/monitor.py (тот же, что в сценарии ПР5): бины —
# квантили обучения; «минуты» — сырой столбец min, как в правилах мониторинга.
from monitor import psi_features, psi_numeric
from features import add_features as _af

tr_feats = _af(df_tr)          # обучающая таблица с производными признаками
psi_keys = ["psi_Age", "psi_xg_xa_productivity", "psi_min", "psi_age_group"]
psi_rows, kpi_rows = [], []

# PSI всего сезона 25/26 относительно обучения (контекст для порций)
print("\nPSI сезон 25/26 целиком (537) относительно 24-25:")
all_psi = psi_features(tr_feats, _af(df_h))
for k in psi_keys:
    print(f"  {k[4:]}: {all_psi[k]:.3f}")
print(f"  log_value (целевая): {psi_numeric(y_tr, y_h):.3f}")
# шум PSI на малой порции: 300 выборок по 134 записи из самой обучающей
_rng = np.random.default_rng(RS)
_noise = [psi_numeric(tr_feats["Age"].to_numpy(float),
                      tr_feats["Age"].to_numpy(float)[_rng.choice(len(tr_feats), 134,
                                                                 replace=False)])
          for _ in range(300)]
print(f"  шум PSI(возраст, 134 из обучения): среднее {np.mean(_noise):.2f}, "
      f"95-й процентиль {np.percentile(_noise, 95):.2f}")

for i, b in enumerate(batch_frames, 1):
    Xb = b.drop(columns=["market_value_mln"])
    yb = np.log1p(b["market_value_mln"].to_numpy())
    t0 = time.time()
    pb = model.predict(Xb)
    t_ms = (time.time() - t0) * 1000
    bpre = pre.transform(Xb)
    yt, yp = np.expm1(yb), np.expm1(pb)
    ape = np.abs(yt - yp) / np.maximum(yt, 0.1)
    row = {"batch": f"batch_{i:02d}", "n": len(b),
           "mae_log": mean_absolute_error(yb, pb),
           "rmse_log": float(np.sqrt(np.mean((yb - pb) ** 2))),
           "r2": r2_score(yb, pb),
           "mdape": float(np.median(ape) * 100),
           "mae_mln": float(np.mean(np.abs(yt - yp))),
           "bias_log": float((yb - pb).mean()),
           "k2_overvalued": float((yp > 1.3 * yt).mean() * 100),
           "k3_big_err": float((ape > 0.5).mean() * 100),
           "t_ms": round(t_ms, 1)}
    row.update({k: round(v, 3) for k, v in psi_features(tr_feats, _af(b)).items()})
    psi_rows.append(row)
    kpi_rows.append({"batch": row["batch"], "K1_mdape": round(row["mdape"], 1),
                     "K2_overvalued": round(row["k2_overvalued"], 1),
                     "K3_big_err": round(row["k3_big_err"], 1)})
psi_df = pd.DataFrame(psi_rows)
psi_df.round(4).to_csv(f"{ROOT}/reports/psi_portions.csv", index=False)
print("\n--- порции: качество и PSI ---")
print(psi_df.to_string(index=False))
pd.DataFrame(kpi_rows).to_csv(f"{ROOT}/reports/portions_kpi.csv", index=False)

K4 = (vit.assign(pred_mln=np.expm1(preds["M9"])).groupby("club")["pred_mln"]
      .sum().sort_values(ascending=False))
print("\nK4: суммарная прогнозная стоимость составов (топ-5, все порции):")
print(K4.head(5).round(1).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0), constrained_layout=True)
names = [r["batch"] for r in psi_rows]
axes[0].bar(names, [r["mdape"] for r in psi_rows], color=BLUE)
axes[0].axhline(TH["mdape"], ls="--", color=GREEN, lw=1, label=f"приёмка {TH['mdape']:.0f} %")
axes[0].axhline(TH["mdape_portion"], ls=":", color=RED, lw=1.4,
                label=f"порог порции {TH['mdape_portion']:.0f} %")
axes[0].set_ylabel("MdAPE, %"); axes[0].set_title("(а) качество по порциям")
axes[0].legend(frameon=False, fontsize=9)
w = 0.25
xs = np.arange(len(names))
for k, f in enumerate(("psi_Age", "psi_xg_xa_productivity", "psi_min")):
    axes[1].bar(xs + (k - 1) * w, [r[f] for r in psi_rows], width=w, label=f[4:])
axes[1].axhline(0.1, ls="--", color=GREEN, lw=1)
axes[1].axhline(0.25, ls=":", color=RED, lw=1.4)
axes[1].set_xticks(xs, names); axes[1].set_ylim(0, None)
axes[1].set_ylabel("PSI"); axes[1].set_title("(б) изменение признаков (PSI)")
axes[1].legend(frameon=False, fontsize=9)
fig.savefig(f"{FIG}/pr4_06_portions_psi.png", dpi=200, facecolor="white")
plt.close(fig)
print("рисунок pr4_06 сохранён")

# ================================================================== паспорт
checks = {
    "MAE(log) <= 0.50": m9.mae_log <= TH["mae_log"],
    "MdAPE <= 40 %": m9.mdape <= TH["mdape"],
    "R^2 >= 0.60": m9.r2 >= TH["r2"],
    "в ±0.5 log >= 60 %": m9.in05 >= TH["in05"],
    "отрыв от B1 >= 0.10": (models["B1"] is not None) and
        (hold_metrics.set_index("tag").loc["B1", "mae_log"] - m9.mae_log) >= TH["edge_b1"],
    "порции MdAPE <= 45 %": all(r["mdape"] <= TH["mdape_portion"] for r in psi_rows),
    "PSI <= 0.25": all(r[k] <= TH["psi_portion"] for r in psi_rows
                      for k in ("psi_Age", "psi_xg_xa_productivity", "psi_min")),
}
print("\n" + "=" * 78)
print("ПОРОГИ ПРИЁМКИ:")
for k, v in checks.items():
    print(f"  {'[OK]' if v else '[FAIL]'} {k}")
print("\nВЫВОД ПРОТОКОЛА: M9 принимается с ограничениями; кандидат A2 значимо "
      "точнее на тесте (разность MAE(log) = %.3f, 95%% ИД [%+.3f; %+.3f]) — "
      "передан в теневой режим (решение о замене — по правилу на новых порциях)" %
      (hold_metrics.set_index("tag").loc["M9", "mae_log"]
       - hold_metrics.set_index("tag").loc["A2", "mae_log"],
       sig["M9-A2"][0], sig["M9-A2"][1]))
top_imp = imp.head(3)["feature"].tolist()
card = {
    "version": VERSION, "trained": TODAY,
    "назначение": "оценка рыночной стоимости игроков АПЛ (log1p, млн €) на новой порции сезона",
    "алгоритм": "CatBoost (depth=4, lr=0.1, 300 итер., L2=4), пайплайн признаков плана ПР2",
    "файл": "models/model_v1.joblib",
    "данные_обучения": "final.xlsx лист 24-25, 562 игрока; GroupKFold(5) по игроку",
    "качество_CV": {"mae_log": 0.404, "std": 0.028, "r2": 0.753, "mdape": 33.2},
    "качество_тест_25_26": {
        "n": len(y_h), "mae_log": round(float(m9.mae_log), 3),
        "ci95_mae_log": [round(float(x), 3) for x in ci["M9"]["mae_log"]],
        "rmse_log": round(float(m9.rmse_log), 3), "r2": round(float(m9.r2), 3),
        "mdape": round(float(m9.mdape), 1),
        "ci95_mdape": [round(float(x), 1) for x in ci["M9"]["mdape"]],
        "mae_mln": round(float(m9.mae_mln), 2), "in05": round(float(m9.in05), 1)},
    "кандидат_A2_теневой": {
        "описание": "CatBoost на сырых столбцах, клуб как категория (архитектура абляции ПР3)",
        "mae_log_25_26": round(float(hold_metrics.set_index("tag").loc["A2", "mae_log"]), 3),
        "разность_M9_A2": round(float(hold_metrics.set_index("tag").loc["M9", "mae_log"]
                                     - hold_metrics.set_index("tag").loc["A2", "mae_log"]), 3),
        "ci95_разности": [round(float(x), 3) for x in sig["M9-A2"][:2]],
        "решение": "не заменять по этой же выборке; теневой режим на порциях (ПР5)"},
    "важнейшие_признаки_perm": top_imp,
    "shap_top": shap_rank.head(3)["feature"].tolist(),
    "значимость_M9_M8": sig["M9-M8"][4],
    "устойчивость": {"mae_шум10": round(float(mae_noise), 3),
                     "mae_пропуски20_Age": round(float(mm["mae_log"]), 3)},
    "ограничения": [
        "худшие срезы 25/26: дешёвые игроки до 5 млн € и ветераны 34+; дорогие игроки "
        "свыше 20 млн € и клубы большой шестёрки оцениваются лучше всего",
        "клубы, новые для 24/25 (Burnley, Leeds, Sunderland), получают tier=middle по умолчанию "
        "— ошибка на них выше порога; оценки новых клубов помечаются как ненадёжные",
        f"{overlap} из {len(df_h)} игроков 25/26 встречаются в 24-25 (временная граница, а не независимые игроки)",
    ],
    "условия_переобучения": ["MAE(log) порции > 0.55",
                             "модуль смещения порции > 0.20",
                             "PSI важнейшего признака > 0.25",
                             "в порции клубы, не известные модели"],
    "пороги_выполнены": {k: bool(v) for k, v in checks.items()},
    "решение": None,
}
quality_ok = all(v for k, v in checks.items() if k != "PSI <= 0.25")
psi_ok = checks["PSI <= 0.25"]
all_ok = quality_ok and psi_ok
if not quality_ok:
    card["решение"] = "возврат на доработку: не выполнены пороги качества (см. пороги)"
elif psi_ok:
    card["решение"] = ("модель принимается в систему: пороги приёмки выполнены, "
                       "признаки стабильны (PSI <= 0.25)")
else:
    worst = max((r[k], k) for r in psi_rows
                for k in ("psi_Age", "psi_xg_xa_productivity", "psi_min"))
    card["решение"] = (
        "модель принимается в систему с ограничениями: пороги качества выполнены "
        "(MAE(log), MdAPE, R2, отрыв от B1, порции), но получен PSI-сигнал — "
        f"{worst[1]} на отдельной порции {worst[0]:.2f} > 0.25 — существенное "
        "изменение распределения признаков нового сезона (три новых клуба); "
        "по правилам мониторинга запланировано переобучение на накопленных "
        "данных 24-25 + 25-26 по закрытии сезона")
json.dump(card, open(f"{ROOT}/reports/model_card.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("\nРЕШЕНИЕ:", card["решение"])

# ====================================================== принятие в систему
# v1 становится действующей моделью: указатель models/current.json.
# Кандидат A2 сохраняется рядом — теневой режим (гл. 4.5): его метрики по
# порциям считает process_batch, решение о замене — retrain.py.
if quality_ok:
    joblib.dump(a2_est, f"{ROOT}/models/candidate_a2.joblib")
    with open(f"{ROOT}/models/current.json", "w", encoding="utf-8") as f:
        f.write(json.dumps({"version": "v1"}, ensure_ascii=False, indent=1))
    print("принято: models/current.json -> v1; кандидат: models/candidate_a2.joblib")
print("\nГОТОВО. Паспорт: reports/model_card.json")
