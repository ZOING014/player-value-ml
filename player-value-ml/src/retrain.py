# -*- coding: utf-8 -*-
"""Переобучение и замена модели по правилу гл. 3.2 (раздел 7 отчёта ПР5).

    python src/retrain.py             # претендент v2 против действующей v1
    python src/retrain.py --rollback  # откат указателя current.json к v1

Правило замены (сформулировано ДО эксперимента):
- претендент — архитектура A2 (CatBoost на «сырых» столбцах, клуб как категория),
  обучается на накопленных размеченных данных: сезон 2024/25 (562), порции
  batch_01–03 (403) и 70 % порции batch_04 (94) — всего 1059 записей;
- сравнение с действующей моделью на одних и тех же записях — оставшихся
  30 % последней порции (последние 40 записей batch_04), которые претендент
  не видел; разбиение детерминированное, без случайности: первые 70 % строк
  порции — в обучение, последние 30 % — на сравнение;
- претендент заменяет действующую модель, если MAE(log) не хуже более чем
  на 0.02, MdAPE (K1) ниже и модуль смещения не превышает порог 0.20.
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F
from features import CatBoostFix

ROOT = F.ROOT
RS = 42
V2_PARAMS = dict(depth=4, learning_rate=0.1, iterations=300, l2_leaf_reg=4)
EDGE_WORSE = 0.02      # допустимое ухудшение MAE(log)
BIAS_LIMIT = 0.20      # порог смещения мониторинга


def _mdape(y, p):
    yt, yp = np.expm1(y), np.expm1(p)
    return float(np.median(np.abs(yt - yp) / np.maximum(yt, 0.1)) * 100)


def load_accumulated():
    """Накопленные размеченные данные: 24-25 + batch_01..03 + 70 % batch_04."""
    frames, seen = [], set()
    src = F.clean(F.load_season(F.SRC, "24-25"))
    frames.append(src)
    seen.update(src["player"])

    parts = []
    for i in range(1, 5):
        p = ROOT / "data" / "incoming" / f"batch_0{i}.csv"
        if not p.exists():
            sys.exit(f"нет файла {p} — сначала обработайте порции (README, шаг 4)")
        b = F.clean(pd.read_csv(p))
        if i < 4:
            parts.append(b)                    # порции 1–3 целиком
        else:
            parts.append(b.iloc[:-40])         # 70 % (94 записи) в обучение
    train_70 = pd.concat(frames + parts[:-1] + [parts[-1]], ignore_index=True)
    test = pd.read_csv(ROOT / "data" / "incoming" / "batch_04.csv").iloc[-40:]
    return train_70, test


def build_v2(train_70):
    """Претендент v2: архитектура A2, те же гиперпараметры, что у v1."""
    y = np.log1p(train_70["market_value_mln"].to_numpy())
    v2 = F.make_cat_pipeline(
        CatBoostFix(cat_features=F.CAT_RAW, random_seed=RS, verbose=0,
                    allow_writing_files=False, **V2_PARAMS),
        num_cols=F.NUM_RAW, cat_cols=F.CAT_RAW, engineered=False)
    v2.fit(F.raw_X(train_70), y)
    return v2


def main():
    models = ROOT / "models"
    cur = json.loads((models / "current.json").read_text(encoding="utf-8"))
    version = cur["version"]

    if "--rollback" in sys.argv:
        if "previous" not in cur:
            sys.exit("откат невозможен: в current.json нет поля previous")
        cur["version"], cur["previous"] = cur["previous"], None
        (models / "current.json").write_text(
            json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"rollback": True, "restored": cur["version"]},
                         ensure_ascii=False))
        return

    # действующая модель и накопленные данные
    v1 = joblib.load(models / f"model_{version}.joblib")
    train_70, test = load_accumulated()
    print(f"накоплено для претендента: {len(train_70)} записей "
          f"(562 игрока 2024/25 + 403 из порций 1–3 + 94 из порции 4)")
    print(f"сравнение на {len(test)} записях — оставшихся 30 % порции 4")

    # претендент v2
    v2 = build_v2(train_70)

    y = np.log1p(test["market_value_mln"].to_numpy())
    X = F.raw_X(F.clean(test))
    p1 = v1.predict(X)
    p2 = v2.predict(X)

    r = {
        "version_old": version, "version_new": "v2",
        "n_compare": len(test),
        "mae_log": {"v1": round(float(np.abs(y - p1).mean()), 3),
                    "v2": round(float(np.abs(y - p2).mean()), 3)},
        "mdape_pct": {"v1": round(_mdape(y, p1), 1), "v2": round(_mdape(y, p2), 1)},
        "bias_log": {"v1": round(float((y - p1).mean()), 3),
                     "v2": round(float((y - p2).mean()), 3)},
    }
    mae_ok = r["mae_log"]["v2"] <= r["mae_log"]["v1"] + EDGE_WORSE
    mdape_ok = r["mdape_pct"]["v2"] < r["mdape_pct"]["v1"]
    bias_ok = abs(r["bias_log"]["v2"]) <= BIAS_LIMIT
    replace = bool(mae_ok and mdape_ok and bias_ok)
    r["rule"] = {"не хуже на 0.02 по MAE(log)": mae_ok,
                 "MdAPE ниже": mdape_ok,
                 "смещение в пределах 0.20": bias_ok,
                 "replace": replace}

    print(f"\nсравнение на {len(test)} записях (последние 30 % порции batch_04):")
    for k, label in (("mae_log", "MAE(log)"), ("mdape_pct", "MdAPE, %"),
                     ("bias_log", "смещение факт-прогноз")):
        print(f"  {label:>24}: v1 {r[k]['v1']:+} против v2 {r[k]['v2']:+}"
              if k != "mae_log" else
              f"  {label:>24}: v1 {r[k]['v1']} против v2 {r[k]['v2']}")
    for k, v in r["rule"].items():
        if k != "replace":
            print(f"  правило «{k}»: {'выполнено' if v else 'НЕ выполнено'}")

    if not replace:
        r["decision"] = "претендент отклонён: правило замены не выполнено"
        print("\n" + r["decision"])
        return

    # замена: файл модели, карточка, указатель
    joblib.dump(v2, models / "model_v2.joblib")
    card = {
        "version": "v2", "trained": str(date.today()),
        "previous": version,
        "причина_замены": ("сигналы мониторинга после batch_04: игроки новых клубов "
                           "с ошибкой выше порога и устойчивое отставание действующей "
                           "модели от кандидата во всех порциях"),
        "архитектура": "A2 из ПР3: CatBoost на «сырых» столбцах, клуб как категория",
        "гиперпараметры": V2_PARAMS, "random_state": RS,
        "данные_обучения": ("final.xlsx лист 24-25 (562) + batch_01–03 (403) "
                            "+ 70 % batch_04 (94) = 1059 записей"),
        "сравнение": r,
        "правило_замены": ("MAE(log) не хуже более чем на 0.02, MdAPE ниже, "
                           "модуль смещения <= 0.20 — все условия выполнены"),
    }
    (models / "model_v2.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    cur = {"version": "v2", "previous": version}
    (models / "current.json").write_text(
        json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
    r["decision"] = "претендент v2 заменяет действующую модель (current.json -> v2)"
    print("\n" + r["decision"] + "; откат: python src/retrain.py --rollback")
    print(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
