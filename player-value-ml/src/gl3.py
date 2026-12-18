import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')                      
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm


for _p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',      
           'C:/Windows/Fonts/dejavusans.ttf'):                    
    if Path(_p).exists():
        fm.fontManager.addfont(_p)
        break
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({'font.size': 12.5, 'axes.titlesize': 14, 'axes.labelsize': 12.5,
                     'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5,
                     'legend.fontsize': 11.5})

C_MAIN = '#2F4B7C'; C_ACC = '#C00000'; C_LIGHT = '#9DB4D0'
C_GRAY = '#B0B8C4'; C_GREEN = '#2E7D5B'


def pick_out_dir():
    if len(sys.argv) > 1:
        d = Path(sys.argv[1])
        d.mkdir(parents=True, exist_ok=True)
        return d
    here = Path(__file__).resolve().parent
    for base in [here, *list(here.parents)[:3]]:
        for cand in (base / 'reports' / 'figures', base / 'figures'):
            if cand.is_dir() and any(cand.glob('*.png')):
                return cand
    out = here / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    return out


FIG = pick_out_dir()
print('Папка для рисунков:', FIG)


def save(fig, name):
    fig.savefig(f'{FIG / name}.png', dpi=200, facecolor='white', edgecolor='none')
    plt.close(fig)
    print('сохранён', name + '.png')



rows = [
    ('B0. Константа (медиана)',             0.873, 0.068, 'base'),
    ('B1. Правило: клуб × позиция × возраст', 0.687, 0.057, 'base'),
    ('M5. Дерево без ограничения глубины',  0.604, 0.034, 'weak'),
    ('M4. Дерево решений (глубина 5)',      0.526, 0.047, 'weak'),
    ('M3. kNN (k = 5)',                     0.510, 0.038, 'weak'),
    ('M0. Линейная регрессия',              0.461, 0.022, 'lin'),
    ('M2. Lasso, L1 (альфа = 0.003)',       0.457, 0.024, 'lin'),
    ('M1. Ridge, L2 (альфа = 10)',          0.457, 0.026, 'lin'),
    ('M7. SVR, ядро RBF (C = 3)',           0.439, 0.033, 'ens'),
    ('M6. Случайный лес (300 деревьев)',    0.427, 0.029, 'ens'),
    ('M8. CatBoost (умолчания)',            0.412, 0.031, 'ens'),
    ('M9. CatBoost (после подбора), итог', 0.404, 0.028, 'best'),
    ('A2. CatBoost на «сырых» столбцах (абляция)', 0.393, 0.014, 'abl'),
]
cmap = {'base': C_GRAY, 'lin': C_LIGHT, 'weak': '#C9CfD8',
        'ens': C_MAIN, 'best': C_ACC, 'abl': '#E4A19C'}
names = [r[0] for r in rows]; vals = [r[1] for r in rows]
stds = [r[2] for r in rows]; cols = [cmap[r[3]] for r in rows]

fig, ax = plt.subplots(figsize=(9.5, 6.2))
y = np.arange(len(rows))
ax.barh(y, vals, xerr=stds, color=cols, height=0.62,
        error_kw=dict(lw=1, capsize=2, ecolor='#555555'))
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11)
ax.invert_yaxis()
for yi, v in zip(y, vals):
    ax.text(v + 0.012, yi, f'{v:.3f}', va='center', fontsize=9.5)
ax.set_xlabel('MAE(log), среднее ± ст. откл. по 5 блокам GroupKFold')
ax.set_title('Сравнение 15 конфигураций моделей по кросс-валидации (сезон 2024/25)')
ax.set_xlim(0, 1.0)
ax.grid(axis='x', alpha=0.3)
fig.tight_layout()
save(fig, 'risunok_3_1_model_comparison')

slices = [
    ('Вратари (n = 40)', 36.9), ('Защитники (n = 182)', 36.9),
    ('Полузащитники (n = 153)', 36.3), ('Нападающие (n = 162)', 35.0),
    ('Клубы top6 (n = 159)', 34.5), ('Клубы middle (n = 221)', 48.8),
    ('Клубы bottom (n = 157)', 33.0),
    ('Возраст 17–21 (n = 83)', 46.9), ('Возраст 22–25 (n = 164)', 29.2),
    ('Возраст 26–29 (n = 186)', 35.7), ('Возраст 30–33 (n = 72)', 42.0),
    ('Возраст 34+ (n = 32)', 119.1),
    ('Известные клубы (n = 457)', 33.9), ('Новые клубы (n = 80)', 91.3),
    ('Стоимость до 5 млн € (n = 120)', 129.3),
    ('Стоимость 5–20 млн € (n = 187)', 36.8),
    ('Стоимость свыше 20 млн € (n = 230)', 27.3),
]
names = [s[0] for s in slices]; vals = [s[1] for s in slices]
cols = [C_ACC if v > 60 else (C_MAIN if v < 40 else C_LIGHT) for v in vals]

fig, ax = plt.subplots(figsize=(9, 6.6))
y = np.arange(len(slices))
ax.barh(y, vals, color=cols, height=0.62)
ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11)
ax.invert_yaxis()
ax.axvline(36.3, color='#555555', ls='--', lw=1)
ax.text(37.5, len(slices) - 0.3, 'среднее по выборке 36.3 %', fontsize=9.5, color='#555555')
for yi, v in zip(y, vals):
    ax.text(v + 1.5, yi, f'{v:.1f}', va='center', fontsize=9.5)
ax.set_xlabel('MdAPE, %')
fig.suptitle('Ошибка MdAPE итоговой модели v1 по срезам выборки 2025/26', fontsize=13.5)
ax.set_xlim(0, 145)
ax.grid(axis='x', alpha=0.3)
fig.tight_layout(rect=[0, 0, 1, 0.96])
save(fig, 'risunok_4_1_mdape_slices')


batches = ['batch_01\n(135)', 'batch_02\n(134)', 'batch_03\n(134)', 'batch_04\n(134)']
mae_v1 = [0.471, 0.396, 0.461, 0.477]
mae_a2 = [0.386, 0.344, 0.388, 0.422]
psi_age = [0.205, 0.048, 0.027, 0.216]
psi_xg = [0.091, 0.075, 0.113, 0.053]
psi_min = [0.070, 0.123, 0.055, 0.042]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(4); w = 0.36
a.bar(x - w / 2, mae_v1, w, label='Действующая модель v1', color=C_MAIN)
a.bar(x + w / 2, mae_a2, w, label='Кандидат A2', color=C_LIGHT)
a.axhline(0.55, color=C_ACC, ls='--', lw=1.2)
a.text(3.42, 0.556, 'порог 0.55', fontsize=9, color=C_ACC, ha='right', va='bottom')
for xi, (v1, v2) in enumerate(zip(mae_v1, mae_a2)):
    a.text(xi - w / 2, v1 + 0.008, f'{v1:.3f}', ha='center', fontsize=7.5)
    a.text(xi + w / 2, v2 + 0.008, f'{v2:.3f}', ha='center', fontsize=7.5)
a.set_xticks(x); a.set_xticklabels(batches, fontsize=8)
a.set_ylabel('MAE(log)')
a.set_ylim(0, 0.74)
a.set_title('(а) Качество по порциям 2025/26', fontsize=11.5)
a.legend(frameon=False, fontsize=9.5, loc='upper left', ncol=2)
a.grid(axis='y', alpha=0.3)

b.axhspan(0.10, 0.25, color='#FEF3C7', alpha=0.6, zorder=0)
b.axhline(0.25, color=C_ACC, ls='--', lw=1.2)
b.text(3.45, 0.262, 'порог 0.25', fontsize=9, color=C_ACC, ha='right', va='bottom')
b.text(1.5, 0.20, 'зона предупреждения 0.10–0.25', fontsize=8.5, color='#92400E', ha='center')
b.bar(x - w, psi_age, w * 0.9, label='PSI возраст', color=C_MAIN)
b.bar(x, psi_xg, w * 0.9, label='PSI xG + xA', color=C_LIGHT)
b.bar(x + w, psi_min, w * 0.9, label='PSI минуты', color=C_GRAY)
for xi, (v1, v2, v3) in enumerate(zip(psi_age, psi_xg, psi_min)):
    for off, v in [(-w, v1), (0, v2), (w, v3)]:
        b.text(xi + off, v + 0.006, f'{v:.2f}', ha='center', fontsize=9)
b.set_xticks(x); b.set_xticklabels(batches, fontsize=8)
b.set_ylabel('PSI')
b.set_ylim(0, 0.40)
b.set_title('(б) Дрейф признаков относительно обучения', fontsize=11.5)
b.legend(frameon=False, fontsize=9.5, loc='upper left', ncol=3)
b.grid(axis='y', alpha=0.3)
fig.tight_layout()
save(fig, 'risunok_4_3_portions_psi')


matplotlib.rcdefaults()
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
metrics = [
    ('MAE(log)', [0.517, 0.360], 'порог 0.55', 0.55),
    ('MdAPE, %', [42.8, 34.8], 'лучше = ниже', None),
    ('Смещение |факт − прогноз|', [0.068, 0.062], 'порог 0.20', 0.20),
]
for ax, (title, vals, note, thr) in zip(axes, metrics):
    bars = ax.bar(['v1\n(действующая)', 'v2\n(претендент)'], vals,
                  color=[C_MAIN, C_GREEN], width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02, f'{v}',
                ha='center', fontsize=10.5, fontweight='bold')
    if thr:
        ax.axhline(thr, color=C_ACC, ls='--', lw=1)
        ax.text(0.98, thr, f' {note}', fontsize=9, color=C_ACC, va='bottom', ha='right')
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis='x', labelsize=9)
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(axis='y', alpha=0.3)
fig.suptitle('Сравнение действующей модели v1 и претендента v2 '
             'на 30 % порции batch_04 (40 записей)', y=0.98, fontsize=11)
fig.tight_layout(rect=[0, 0.03, 1, 0.91])
save(fig, 'risunok_4_4_v1_v2')

print()
print('Готово. Соответствие файлам курсовой:')
print('  Рисунок 3.1 -> risunok_3_1_model_comparison.png')
print('  Рисунок 4.1 -> risunok_4_1_mdape_slices.png')
print('  Рисунок 4.3 -> risunok_4_3_portions_psi.png')
print('  Рисунок 4.4 -> risunok_4_4_v1_v2.png')
