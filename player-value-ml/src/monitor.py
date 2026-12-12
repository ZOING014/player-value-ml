import numpy as np
import pandas as pd

PSI_BINS = 10
PSI_WARN, PSI_ALARM = 0.10, 0.25
MAE_ALARM = 0.55
BIAS_ALARM = 0.20
MDAPE_ACCEPT = 40.0
K2_JUMP = 5.0


def psi_numeric(train_col, port_col, bins=PSI_BINS):
    a = np.asarray(train_col, dtype=float)
    b = np.asarray(port_col, dtype=float)
    qs = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(a, qs)[0] / len(a)
    c = np.histogram(b, qs)[0] / max(len(b), 1)
    e, c = np.maximum(e, 1e-6), np.maximum(c, 1e-6)
    return float(np.sum((c - e) * np.log(c / e)))


def psi_categorical(train_col, port_col):
    a = pd.Series(list(train_col)).astype(str)
    b = pd.Series(list(port_col)).astype(str)
    levels = sorted(set(a) | set(b))
    e = np.array([(a == l).mean() for l in levels])
    c = np.array([(b == l).mean() for l in levels])
    e, c = np.maximum(e, 1e-6), np.maximum(c, 1e-6)
    return float(np.sum((c - e) * np.log(c / e)))


def psi_features(train_frame, batch_frame):
    return {
        "psi_Age": psi_numeric(train_frame["Age"], batch_frame["Age"]),
        "psi_xg_xa_productivity": psi_numeric(train_frame["xg_xa_productivity"],
                                              batch_frame["xg_xa_productivity"]),
        "psi_min": psi_numeric(train_frame["min"], batch_frame["min"]),
        "psi_age_group": psi_categorical(train_frame["age_group"],
                                         batch_frame["age_group"]),
    }


def check_thresholds(cur, prev=None):

    out = []
    if "mdape_pct" in cur and cur["mdape_pct"] > MDAPE_ACCEPT:
        out.append(f"MdAPE {cur['mdape_pct']:.1f} % выше порога приёмки "
                   f"{MDAPE_ACCEPT:.0f} % (K1)")
    if "mae_log" in cur and cur["mae_log"] > MAE_ALARM:
        out.append(f"СИГНАЛ: MAE(log) {cur['mae_log']:.3f} выше порога {MAE_ALARM} "
                   "— правило переобучения")
    if "bias_log" in cur and abs(cur.get("bias_log", 0.0)) > BIAS_ALARM:
        out.append(f"СИГНАЛ: смещение {cur['bias_log']:+.3f} по модулю выше "
                   f"{BIAS_ALARM} — правило переобучения")
    for k in ("psi_Age", "psi_xg_xa_productivity", "psi_min"):
        if k in cur:
            v = cur[k]
            if v > PSI_ALARM:
                out.append(f"СИГНАЛ: {k[4:]} PSI {v:.2f} > {PSI_ALARM} — "
                           "правило переобучения")
            elif v > PSI_WARN:
                out.append(f"предупреждение: {k[4:]} PSI {v:.2f} в зоне "
                           f"{PSI_WARN}–{PSI_ALARM} (посмотреть, не действовать)")
    if prev and "k2_overvalued_pct" in cur and "k2_overvalued_pct" in prev:
        d = cur["k2_overvalued_pct"] - prev["k2_overvalued_pct"]
        if d > K2_JUMP:
            out.append(f"предупреждение: доля переоценённых (K2) выросла на "
                       f"{d:.1f} п. п. к предыдущей порции")
    if cur.get("new_clubs_n", 0) > 0:
        out.append(f"предупреждение: {cur['new_clubs_n']} игроков клубов, не "
                   f"известных модели (MAE(log) на них {cur.get('new_clubs_mae', float('nan')):.3f},"
                   " ограничение паспорта) — сигнал к переобучению по накоплении порций")
    if cur.get("rejected_pct", 0) > 5:
        out.append("предупреждение: доля отбракованных записей выше 5 % (K5)")
    return out
