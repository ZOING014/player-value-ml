# -*- coding: utf-8 -*-
"""Сценарий обновления: обработка новой порции одной командой (листинг 2 отчёта).

    python src/process_batch.py data/incoming/batch_01.csv

Цепочка: загрузка -> проверки Д1–Д7 + Q8 -> очистка -> признаки и прогноз
действующей модели -> три причины SHAP (F-04) -> теневая обработка кандидатом
A2 -> сохранение в хранилище -> показатели K1–K5 и PSI -> запись в журнал ->
предупреждения мониторинга. Идемпотентно: повторный запуск той же порции
перезаписывает результаты, дубликатов нет (N-03, N-04).
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F
from features import CatBoostFix
import monitor
import quality
import storage

ROOT = F.ROOT
SEASON_CLUBS = quality.season_clubs(F.SRC, "25-26")   # 20 клубов сезона 2025/26


# ---------------------------------------------------------------- модели
def load_models():
    """Действующая модель (по указателю models/current.json) + кандидат A2."""
    cur = json.loads((ROOT / "models" / "current.json").read_text(encoding="utf-8"))
    version = cur["version"]
    model = joblib.load(ROOT / "models" / f"model_{version}.joblib")
    cand_path = ROOT / "models" / "candidate_a2.joblib"
    if not cand_path.exists():
        # кандидат ещё не сохранён ПР4 — обучаем здесь же (24-25, те же параметры)
        tr = F.clean(F.load_season(F.SRC, "24-25"))
        y = np.log1p(tr.market_value_mln.to_numpy())
        cand = F.make_cat_pipeline(
            CatBoostFix(cat_features=F.CAT_RAW, random_seed=42, verbose=0,
                        allow_writing_files=False, depth=4, learning_rate=0.1,
                        iterations=300, l2_leaf_reg=4),
            num_cols=F.NUM_RAW, cat_cols=F.CAT_RAW, engineered=False)
        cand.fit(F.raw_X(tr), y)
        joblib.dump(cand, cand_path)
    else:
        cand = joblib.load(cand_path)
    return model, version, cand


# ---------------------------------------------------------------- показатели
def compute_metrics(out, y_true_log, pred_log, cand_log, new_mask):
    """K1–K3, качество и теневые метрики кандидата для одной порции."""
    yt = np.expm1(y_true_log)
    yp = np.expm1(pred_log)
    yc = np.expm1(cand_log)
    ape = np.abs(yt - yp) / np.maximum(yt, 0.1)
    m = {
        "n": len(out),
        "mae_log": float(np.abs(y_true_log - pred_log).mean()),
        "rmse_log": float(np.sqrt(np.mean((y_true_log - pred_log) ** 2))),
        "r2_log": float(1 - np.sum((y_true_log - pred_log) ** 2)
                        / np.sum((y_true_log - y_true_log.mean()) ** 2)),
        "mdape_pct": float(np.median(ape) * 100),
        "mae_mln": float(np.abs(yt - yp).mean()),
        "bias_log": float((y_true_log - pred_log).mean()),
        "k2_overvalued_pct": float((yp > 1.3 * yt).mean() * 100),
        "k3_big_err_pct": float((ape > 0.5).mean() * 100),
        "median_pred_mln": float(np.median(yp)),
        "new_clubs_n": int(new_mask.sum()),
    }
    m["new_clubs_mae"] = (float(np.abs(y_true_log[new_mask] - pred_log[new_mask]).mean())
                          if new_mask.any() else 0.0)
    m["cand_mae_log"] = float(np.abs(y_true_log - cand_log).mean())
    m["cand_mdape_pct"] = float(np.median(
        np.abs(yt - yc) / np.maximum(yt, 0.1)) * 100)
    return m


def process_batch(path):
    t0 = time.perf_counter()
    con = storage.connect()
    batch = Path(path).stem
    raw = pd.read_csv(path)

    report = quality.check_quality(raw, clubs=SEASON_CLUBS)   # Д1–Д7 + Q8
    if not report["ok"]:
        seconds = time.perf_counter() - t0
        storage.log_run(con, batch, "rejected", len(raw), seconds, "-",
                        "; ".join(quality.failed(report)))
        con.commit(); con.close()
        print(f"[{batch}] ОТКЛОНЕНА ({len(raw)} записей): проверки не пройдены")
        for line in quality.failed(report):
            print(f"  x {line}")
        return {"batch": batch, "status": "rejected",
                "reason": quality.failed(report), "rows": len(raw),
                "seconds": round(seconds, 2)}

    clean_df, ndrop = quality.exclude_violations(raw)
    df = F.build_frame(clean_df)                     # признаки + log_value
    model, version, cand = load_models()

    pred_log = model.predict(F.raw_X(df))
    reasons, _ = F.shap_top3(model, df)              # три причины (F-04)
    cand_log = cand.predict(F.raw_X(df))             # теневой режим (ПР4)

    out = df[["player", "club", "position", "market_value_mln"]].copy()
    out["pred_log"] = pred_log
    out["pred_value_mln"] = np.expm1(pred_log)
    out["y_true_mln"] = out["market_value_mln"]
    out["resid_log"] = np.log1p(out["y_true_mln"]) - pred_log
    out["shap_top3"] = [json.dumps(r, ensure_ascii=False) for r in reasons]
    out["model_version"] = version

    storage.save_raw(con, df.drop(columns=["log_value"], errors="ignore"), batch)
    storage.save_predictions(con, batch, out)

    new_mask = (df["club_main"].isin(quality.NEW_CLUBS_2526)).to_numpy()
    metrics = compute_metrics(out, np.log1p(df["market_value_mln"].to_numpy()),
                              pred_log, cand_log, new_mask)
    metrics.update(monitor.psi_features(F.add_features(F.clean(F.load_season(F.SRC, "24-25"))), df))
    metrics["rejected_pct"] = ndrop / max(len(raw), 1) * 100
    storage.save_metrics(con, batch, metrics, processed_at=None)

    seconds = time.perf_counter() - t0
    storage.log_run(con, batch, "ok", len(df), seconds, version)
    con.commit()

    # предупреждения и сигналы мониторинга (дельты — к предыдущей порции)
    batches_done = [b for (b,) in con.execute(
        "SELECT batch FROM metrics_history GROUP BY batch ORDER BY MIN(rowid)")]
    prev = (storage.last_metrics(con, batches_done[-2])
            if len(batches_done) >= 2 and batches_done[-1] == batch else None)
    warnings = monitor.check_thresholds(metrics, prev)
    con.close()

    print(f"[{batch}] {len(df)} записей, {seconds:.2f} с, модель {version}")
    print(f"  MAE(log) {metrics['mae_log']:.3f} | MdAPE {metrics['mdape_pct']:.1f} % "
          f"| смещение {metrics['bias_log']:+.3f} | медианная оценка "
          f"{metrics['median_pred_mln']:.1f} млн €")
    print(f"  K2 переоценённые {metrics['k2_overvalued_pct']:.1f} % | K3 ошибки > 50 %: "
          f"{metrics['k3_big_err_pct']:.1f} % | новых клубов: {metrics['new_clubs_n']} "
          f"(MAE {metrics['new_clubs_mae']:.3f})")
    print(f"  кандидат A2 (тень): MAE(log) {metrics['cand_mae_log']:.3f}, "
          f"MdAPE {metrics['cand_mdape_pct']:.1f} %")
    print(f"  PSI: возраст {metrics['psi_Age']:.3f} | xG+xA "
          f"{metrics['psi_xg_xa_productivity']:.3f} | минуты {metrics['psi_min']:.3f}")
    for w in warnings:
        print(f"  ! {w}")
    return {"batch": batch, "status": "ok", "rows": len(df),
            "seconds": round(seconds, 2), "model_version": version,
            "warnings": warnings, "metrics": metrics}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("использование: python src/process_batch.py data/incoming/batch_01.csv")
    result = process_batch(sys.argv[1])
    sys.exit(0 if result["status"] == "ok" else 1)
