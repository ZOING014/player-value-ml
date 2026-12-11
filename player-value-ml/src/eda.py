# -*- coding: utf-8 -*-
"""Разведочный анализ (гл. 2 отчёта): рисунки 2.1–2.9 и контрольные числа.

    python src/eda.py

Все числа главы 2 отчёта (асимметрия 2.44 -> -0.44, пик возраста 26.52,
r(xg+xa) = 0.511, медианы англичан/иностранцев 10 против 18 млн €, K²
Д'Агостино 26.55, базовая линейная модель на 25/26 и др.) печатаются в
консоль и сохраняются в reports/eda_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sps
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

FIG = F.ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

C_MAIN, C_ACC, C_GRAY = "#2F4B7C", "#C00000", "#8FA3BF"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13.5,
                     "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "legend.fontsize": 12})
sns.set_theme(style="whitegrid", context="notebook",
              rc={"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13.5,
                  "xtick.labelsize": 12, "ytick.labelsize": 12})


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=200, facecolor="white", edgecolor="none")
    plt.close(fig)
    print("saved", name)


df24 = F.load_season(F.SRC, "24-25")
df25 = F.load_season(F.SRC, "25-26")
for df in (df24, df25):
    df["log_value"] = np.log1p(df["market_value_mln"])
    df["pos_main"] = df["position"].apply(F.primary_pos)
train, future = df24, df25

# ── рис. 2.1: распределение целевой ──────────────────────────────
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(train["market_value_mln"], bins=60, color=C_MAIN)
med = train["market_value_mln"].median()
ax[0].axvline(med, color=C_ACC, ls="--", label=f"Медиана = {med:.1f} млн €")
ax[0].set_title("Распределение market_value_mln (сырое)")
ax[0].set_xlabel("Стоимость, млн €"); ax[0].set_ylabel("Игроков")
ax[0].legend(frameon=False)
ax[1].hist(train["log_value"], bins=40, color=C_MAIN)
ax[1].set_title("Распределение log(1 + market_value_mln)")
ax[1].set_xlabel("log(1 + стоимость)"); ax[1].set_ylabel("Игроков")
fig.tight_layout()
save(fig, "fig_2_1_target_dist")

# ── рис. 2.2: QQ-plot ──────────────────────────────────────────────
stat, p = sps.normaltest(train["log_value"])
fig, ax = plt.subplots(figsize=(6, 4.5))
sps.probplot(train["log_value"], dist="norm", plot=ax)
ax.get_lines()[0].set(marker="o", markersize=4, color=C_MAIN, alpha=0.6)
ax.get_lines()[1].set(color=C_ACC, lw=1.5)
ax.set_title("QQ-plot log(1 + стоимость), сезон 2024/25")
ax.set_xlabel("Теоретические квантили N(0,1)")
ax.set_ylabel("Выборочные квантили log(стоимости)")
ax.text(0.03, 0.95, f"D'Agostino K² = {stat:.2f}\np ≈ 1.7·10$^{{-6}}$",
        transform=ax.transAxes, va="top",
        bbox=dict(boxstyle="round", fc="white", ec="gray"))
fig.tight_layout()
save(fig, "fig_2_2_qq")

# ── рис. 2.3: стоимость по позициям ───────────────────────────────
order = ["GK", "DF", "MF", "FW"]
fig, ax = plt.subplots(figsize=(8, 4))
bp = ax.boxplot([train.loc[train["pos_main"] == p_, "log_value"] for p_ in order],
                labels=order, patch_artist=True,
                medianprops=dict(color="white", lw=2))
for patch in bp["boxes"]:
    patch.set_facecolor(C_MAIN); patch.set_alpha(0.75)
for i, p_ in enumerate(order):
    sub = train.loc[train["pos_main"] == p_, "log_value"]
    ax.text(i + 1, sub.median() + 0.05, f"мед. {sub.median():.2f}", ha="center",
            color=C_ACC, fontsize=9)
ax.set_title("log(стоимость) по основной позиции (2024/25)")
ax.set_xlabel("Позиция"); ax.set_ylabel("log(1 + стоимость), млн €")
fig.tight_layout()
save(fig, "fig_2_3_position")

# ── рис. 2.4: медианная стоимость по клубам ──────────────────────
club_main = train["club"].astype(str).str.split("/").str[0].str.strip()
med_by_club = (train.groupby(club_main)["market_value_mln"].median()
               .dropna().sort_values(ascending=False))
colors = [C_ACC if c in F.BIG6 else C_MAIN for c in med_by_club.index]
fig, ax = plt.subplots(figsize=(9, 6.5))
ax.barh(med_by_club.index[::-1], med_by_club.values[::-1], color=colors[::-1])
for y, v in enumerate(med_by_club.values[::-1]):
    ax.text(v + 0.4, y, f"{v:.1f}", va="center", fontsize=8)
ax.set_title("Медианная стоимость игрока по клубам АПЛ, сезон 2024/25\n"
             "(красным — клубы «большой шестёрки»)")
ax.set_xlabel("Медианная стоимость, млн €")
ax.set_xlim(0, med_by_club.max() * 1.12)
fig.tight_layout()
save(fig, "fig_2_4_clubs")

# ── рис. 2.5: возраст vs стоимость ────────────────────────────────
x = train["Age"].values.astype(float)
y = train["log_value"].values.astype(float)
coef = np.polyfit(x, y, 2)
peak = -coef[1] / (2 * coef[0])
xs = np.linspace(x.min(), x.max(), 200)
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(x, y, c=train["market_value_mln"], cmap="viridis", s=18, alpha=0.7)
ax.plot(xs, np.polyval(coef, xs), color=C_ACC, lw=2, label="Квадратичная аппроксимация")
ax.axvline(peak, color="gray", ls=":", lw=1)
ax.text(peak + 0.3, y.max() * 0.95, f"пик ≈ {peak:.2f} лет", color=C_ACC)
ax.set_title("Возраст и log(стоимость): U-образная зависимость (H3)")
ax.set_xlabel("Возраст, лет"); ax.set_ylabel("log(1 + стоимость), млн €")
cb = fig.colorbar(sc, ax=ax); cb.set_label("Стоимость, млн €")
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
save(fig, "fig_2_5_age")

# ── рис. 2.6: корреляционная матрица ─────────────────────────────
cols = ["Age", "mp", "min", "gls", "ast", "xg", "xA", "chances_created",
        "dribbles_attempted", "duels_won", "crdy", "contract_years_left", "log_value"]
corr = train[cols].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(8.6, 7.4))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1,
            vmax=1, square=True, cbar_kws={"shrink": .85},
            annot_kws={"size": 9.5}, ax=ax)
ax.set_xticklabels([c.get_text().replace("_", "\n") for c in ax.get_xticklabels()],
                   rotation=55, ha="right", fontsize=10.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10.5)
ax.set_title("Корреляционная матрица ключевых признаков и log(стоимости), 2024/25")
fig.tight_layout()
save(fig, "fig_2_6_corr")

# ── рис. 2.7: xG/xA vs стоимость ─────────────────────────────────
sub = train[(train["pos_main"] != "GK") & (train["min"] > 200)]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
r_xg = r_xa = None
for a, col, lab in zip(ax, ["xg", "xA"], ["xG за сезон", "xA за сезон"]):
    sc = a.scatter(sub[col], sub["log_value"], c=sub["Age"], cmap="viridis_r",
                   s=16, alpha=0.75)
    a.set_xlabel(lab); a.set_ylabel("log(1 + стоимость)")
    cb = fig.colorbar(sc, ax=a); cb.set_label("Возраст, лет")
r_xg = sub["xg"].corr(sub["log_value"])
r_xa = sub["xA"].corr(sub["log_value"])
ax[0].set_title(f"xG и стоимость: r = {r_xg:+.2f}")
ax[1].set_title(f"xA и стоимость: r = {r_xa:+.2f}")
fig.tight_layout()
save(fig, "fig_2_7_xg_xa")

# ── рис. 2.8: бейзлайн «прогноз vs факт» (24/25 -> 25/26) ────────
feats = ["Age", "min", "gls", "ast", "xg", "xA", "chances_created",
         "big_chances_created", "tackles", "interceptions",
         "pass_accuracy", "contract_years_left"]
tr = train.dropna(subset=feats + ["log_value"])
fu = future.dropna(subset=feats).copy()
model = LinearRegression().fit(tr[feats], tr["log_value"])
fu["pred_log"] = model.predict(fu[feats])
fu["pred_mln"] = np.expm1(fu["pred_log"])
fig, ax = plt.subplots(figsize=(6.2, 5))
ax.scatter(fu["market_value_mln"], fu["pred_mln"], s=14, alpha=0.6, color=C_MAIN)
lim = [0, max(fu["market_value_mln"].max(), fu["pred_mln"].max()) * 1.05]
ax.plot(lim, lim, "r--", lw=1, label="y = x (идеальный прогноз)")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Фактическая стоимость 2025/26, млн €")
ax.set_ylabel("Прогноз линейной модели (обучение 2024/25), млн €")
ax.set_title("Базовая линейная модель: прогноз и факт")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "fig_2_8_forecast")

# ── рис. 2.9: топ недооценённых / переоценённых ──────────────────
of = fu[(fu["pos_main"] != "GK")].copy()
of["resid"] = of["log_value"] - of["pred_log"]
eps = 0.1
of["dev_pct"] = np.clip((of["market_value_mln"] - of["pred_mln"]) /
                        np.maximum(of["market_value_mln"], eps) * 100, -100, 100)
under = of.nlargest(10, "resid")
over = of.nsmallest(10, "resid")


def bars(ax, df_, color, title):
    labels = (df_["player"].astype(str).str.split(".").str[-1].str.strip() + " (" +
              df_["club"].astype(str).str.split("/").str[0].str[:3] + ")")
    y_pos = np.arange(len(df_))
    ax.barh(y_pos, df_["dev_pct"].values, color=color)
    ax.set_yticks(y_pos); ax.set_yticklabels(labels, fontsize=10)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("Отклонение рынка от прогноза, %")
    ax.set_xlim(-110, 110)
    for bar, v in zip(ax.patches, df_["dev_pct"].values):
        xt = v + 2 if v >= 0 else v - 2
        ax.text(xt, bar.get_y() + bar.get_height() / 2, f"{v:+.0f}%",
                va="center", ha="left" if v >= 0 else "right",
                fontsize=9.5, fontweight="bold")


fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
bars(ax[0], under, C_MAIN, "Топ-10 «недооценённых» моделью (рынок выше прогноза)")
bars(ax[1], over, C_ACC, "Топ-10 «переоценённых» моделью (рынок ниже прогноза)")
fig.tight_layout()
save(fig, "fig_2_9_residuals")

# ── контрольные числа главы 2 ────────────────────────────────────
r_xga = train[["xg", "xA"]].sum(axis=1).corr(train["log_value"])
r_ga = train[["gls", "ast"]].sum(axis=1).corr(train["log_value"])
u = sps.mannwhitneyu(train.loc[train["contract_years_left"] >= 3, "log_value"],
                     train.loc[train["contract_years_left"] < 3, "log_value"])
numbers = {
    "записей_24_25": int(len(train)), "записей_25_26": int(len(future)),
    "медиана_24_25_млн": float(train["market_value_mln"].median()),
    "медиана_25_26_млн": float(future["market_value_mln"].median()),
    "skew_raw": float(train["market_value_mln"].skew()),
    "skew_log": float(train["log_value"].skew()),
    "dagostino_k2": float(stat), "dagostino_p": float(p),
    "пик_возраста_лет": float(peak),
    "r_xg_xa_vs_log": float(r_xga), "r_gls_ast_vs_log": float(r_ga),
    "r_xg_подвыборка": float(r_xg), "r_xa_подвыборка": float(r_xa),
    "медиана_англичане_млн": float(
        train.loc[train["is_english"] == 1, "market_value_mln"].median()),
    "медиана_иностранцы_млн": float(
        train.loc[train["is_english"] == 0, "market_value_mln"].median()),
    "медиана_контракт_более_3": float(
        train.loc[train["contract_years_left"] >= 3, "market_value_mln"].median()),
    "медиана_контракт_менее_3": float(
        train.loc[train["contract_years_left"] < 3, "market_value_mln"].median()),
    "h4_p_value": float(u.pvalue),
    "бейзлайн_MAE_log_25_26": float(np.abs(of["resid"]).mean()),
    "top_corr": {n: float(corr.loc[n, "log_value"])
                 for n in corr["log_value"].drop("log_value")
                 .abs().sort_values(ascending=False).head(10).index},
}
(F.ROOT / "reports" / "eda_numbers.json").write_text(
    json.dumps(numbers, ensure_ascii=False, indent=1), encoding="utf-8")
print("\nконтрольные числа гл. 2:")
for k, v in numbers.items():
    if k != "top_corr":
        print(f"  {k}: {v:.4g}" if isinstance(v, float) else f"  {k}: {v}")
print("done")
