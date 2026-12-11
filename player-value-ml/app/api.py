# -*- coding: utf-8 -*-
"""Программный интерфейс системы — FastAPI (листинг 4 отчёта).

    uvicorn app.api:app --port 8000     # из корня репозитория
    документация: http://localhost:8000/docs

Методы: POST /predict — прогноз по данным одного игрока; GET /player —
последняя сохранённая оценка игрока из хранилища с тремя причинами SHAP
и версией модели (F-07); GET /metrics — показатели последней порции;
GET /health — состояние и версия действующей модели.
"""
import json
import sys
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
import features as F          # noqa: E402
import storage                # noqa: E402
import quality                # noqa: E402

CLUBS_2526 = quality.season_clubs(F.SRC, "25-26")      # 20 клубов сезона 2025/26
POS_LIST = sorted(quality.POSITIONS)                    # 14 позиций


class Player(BaseModel):
    """Строка игрока: 28 полей с ограничениями; некорректные значения
    отклоняются с кодом 422 до обращения к модели."""
    player: str = Field(min_length=1)
    club: Literal[tuple(CLUBS_2526)]
    position: Literal[tuple(POS_LIST)]
    Age: int = Field(ge=14, le=45)
    min: float = Field(ge=0, le=4000)
    mp: int = Field(ge=0, le=38)
    gls: float = Field(ge=0, default=0)
    ast: float = Field(ge=0, default=0)
    xg: float = Field(ge=0, default=0)
    xA: float = Field(ge=0, default=0)
    pass_accuracy: float = Field(ge=0, le=100, default=0)
    accurate_passes: float = Field(ge=0, default=0)
    accurate_long_balls: float = Field(ge=0, default=0)
    chances_created: float = Field(ge=0, default=0)
    big_chances_created: float = Field(ge=0, default=0)
    dribbles_attempted: float = Field(ge=0, default=0)
    successful_crosses: float = Field(ge=0, default=0)
    tackles: float = Field(ge=0, default=0)
    interceptions: float = Field(ge=0, default=0)
    clearances: float = Field(ge=0, default=0)
    duels_won: float = Field(ge=0, default=0)
    saves: float = Field(ge=0, default=0)
    save_pct: float = Field(ge=0, le=100, default=0)
    goals_prevented: float = Field(ge=0, default=0)
    crdy: int = Field(ge=0, le=20, default=0)
    crdr: int = Field(ge=0, le=5, default=0)
    is_english: int = Field(ge=0, le=1, default=0)
    contract_years_left: int = Field(ge=0, le=15, default=0)
    is_gk: int = Field(ge=0, le=1, default=0)


app = FastAPI(title="Система оценки стоимости футболистов АПЛ", version="1.0")


def current_version():
    cur = json.loads((_ROOT / "models" / "current.json").read_text(encoding="utf-8"))
    return cur["version"]


def load_current_model():
    version = current_version()
    return joblib.load(_ROOT / "models" / f"model_{version}.joblib"), version


@app.get("/health")
def health() -> dict:
    try:
        version = current_version()
        return {"status": "ok", "model_version": version}
    except Exception:
        return {"status": "degraded", "model_version": None}


@app.post("/predict")
def predict(player: Player) -> dict:
    df = F.build_frame(pd.DataFrame([player.model_dump()]))
    model, version = load_current_model()
    pred_log = float(model.predict(F.raw_X(df))[0])
    return {"player": player.player,
            "pred_value_mln": round(float(np.expm1(pred_log)), 2),
            "pred_log": round(pred_log, 3), "model_version": version}


@app.get("/player")
def player(name: str = Query(min_length=2)) -> dict:
    con = storage.connect()
    row = con.execute(
        "SELECT batch, pred_value_mln, shap_top3, model_version FROM predictions "
        "WHERE player = ? ORDER BY rowid DESC LIMIT 1", (name,)).fetchone()
    con.close()
    if not row:
        return {"player": name, "found": False}
    return {"player": name, "found": True, "batch": row[0],
            "pred_value_mln": round(float(row[1]), 2),
            "reasons": json.loads(row[2]) if row[2] else [],
            "model_version": row[3]}


@app.get("/metrics")
def metrics() -> dict:
    con = storage.connect()
    m = storage.last_metrics(con)
    if not m:
        con.close()
        return {"batch": None, "model_version": current_version(), "n": 0}
    batch = [b for (b,) in con.execute(
        "SELECT batch FROM metrics_history GROUP BY batch ORDER BY MIN(rowid)")][-1]
    ver = con.execute(
        "SELECT model_version FROM runs WHERE batch = ? AND status = 'ok' "
        "ORDER BY run_id DESC LIMIT 1", (batch,)).fetchone()
    con.close()
    out = {"batch": batch, "model_version": ver[0] if ver else current_version()}
    out.update({k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in m.items()})
    return out
