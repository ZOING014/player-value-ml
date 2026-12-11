# -*- coding: utf-8 -*-
"""Пять автотестов API (листинг 6 отчёта). Запуск из корня репозитория:

    pytest tests/ -v
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "app"))

from fastapi.testclient import TestClient   # noqa: E402

import api                                    # noqa: E402

client = TestClient(api.app)

VALID_PLAYER = {
    "player": "Test Winger", "club": "Arsenal", "position": "RW",
    "Age": 24, "min": 2500, "mp": 33, "gls": 10, "ast": 12,
    "xg": 8.4, "xA": 9.1, "pass_accuracy": 82.5, "accurate_passes": 1450,
    "accurate_long_balls": 40, "chances_created": 60, "big_chances_created": 14,
    "dribbles_attempted": 90, "successful_crosses": 25, "tackles": 20,
    "interceptions": 15, "clearances": 10, "duels_won": 120, "saves": 0,
    "save_pct": 0, "goals_prevented": 0, "crdy": 3, "crdr": 0,
    "is_english": 1, "contract_years_left": 4, "is_gk": 0,
}


def test_health():
    """GET /health отдаёт состояние и версию действующей модели."""
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"] in ("v1", "v2")


def test_predict_valid():
    """POST /predict с корректными данными возвращает оценку с версией модели."""
    r = client.post("/predict", json=VALID_PLAYER)
    assert r.status_code == 200
    body = r.json()
    assert body["player"] == "Test Winger"
    assert body["pred_value_mln"] > 0
    assert body["pred_log"] > 0
    assert body["model_version"] in ("v1", "v2")


def test_predict_invalid_values():
    """Некорректные значения (возраст, позиция, клуб) отклоняются кодом 422
    с сообщением до обращения к модели."""
    bad = dict(VALID_PLAYER, Age=-5, position="XX", club="Real Madrid")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    detail = str(r.json())
    assert "Age" in detail or "greater than or equal to 14" in detail
    assert "Real Madrid" in detail or "club" in detail
    assert "XX" in detail or "position" in detail


def test_player_endpoint():
    """GET /player отдаёт последнюю сохранённую оценку с тремя причинами SHAP
    (требование F-07); если игрок не обработан — found = false."""
    r = client.get("/player", params={"name": "Declan Rice"})
    assert r.status_code == 200
    body = r.json()
    if body.get("found"):
        assert len(body["reasons"]) == 3
        assert body["model_version"] in ("v1", "v2")
        assert body["batch"].startswith("batch_")
    else:
        assert body == {"player": "Declan Rice", "found": False}


def test_boundary_and_metrics():
    """Граничные значения формума проходят; GET /metrics отдаёт показатели
    последней порции (или пустой словарь до первой порции)."""
    edge = dict(VALID_PLAYER, Age=45, mp=38, crdy=20, crdr=5,
                contract_years_left=15, is_english=0)
    r = client.post("/predict", json=edge)
    assert r.status_code == 200
    assert r.json()["pred_value_mln"] > 0

    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    if body.get("n"):
        assert body["batch"].startswith("batch_")
        for key in ("mae_log", "mdape_pct", "bias_log", "psi_Age"):
            assert key in body
