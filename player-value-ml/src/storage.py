# -*- coding: utf-8 -*-
"""Хранилище системы — SQLite data/player_value.db, четыре таблицы (листинг 1 отчёта).

Идемпотентность: первичные ключи (batch, player) и (batch, metric) вместе с
INSERT OR REPLACE — повторная обработка той же порции не создаёт дубликатов,
а перезаписывает результаты.
"""
import json
import sqlite3
from pathlib import Path

import pandas as pd

# корень проекта: src/..
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:
    ROOT = Path.cwd()
DB = ROOT / "data" / "player_value.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_data (
batch TEXT NOT NULL, player TEXT NOT NULL, season TEXT, club TEXT,
position TEXT, Age REAL, min REAL, mp REAL, gls REAL, ast REAL, xg REAL,
xA REAL, pass_accuracy REAL, accurate_passes REAL, accurate_long_balls REAL,
chances_created REAL, big_chances_created REAL, dribbles_attempted REAL,
successful_crosses REAL, tackles REAL, interceptions REAL, clearances REAL,
duels_won REAL, saves REAL, save_pct REAL, goals_prevented REAL,
crdy REAL, crdr REAL, is_english REAL, contract_years_left REAL,
market_value_mln REAL, is_gk REAL,
PRIMARY KEY (batch, player));
CREATE TABLE IF NOT EXISTS predictions (
batch TEXT NOT NULL, player TEXT NOT NULL, pred_log REAL,
pred_value_mln REAL, y_true_mln REAL, resid_log REAL,
shap_top3 TEXT, model_version TEXT NOT NULL,
PRIMARY KEY (batch, player));
CREATE TABLE IF NOT EXISTS metrics_history (
batch TEXT NOT NULL, processed_at TEXT, metric TEXT NOT NULL,
value REAL, PRIMARY KEY (batch, metric));
CREATE TABLE IF NOT EXISTS runs (
run_id INTEGER PRIMARY KEY AUTOINCREMENT, batch TEXT, started_at TEXT,
status TEXT, rows INTEGER, seconds REAL, model_version TEXT, message TEXT);
"""

RAW_COLS = ["batch", "player", "season", "club", "position", "Age", "min", "mp",
            "gls", "ast", "xg", "xA", "pass_accuracy", "accurate_passes",
            "accurate_long_balls", "chances_created", "big_chances_created",
            "dribbles_attempted", "successful_crosses", "tackles",
            "interceptions", "clearances", "duels_won", "saves", "save_pct",
            "goals_prevented", "crdy", "crdr", "is_english",
            "contract_years_left", "market_value_mln", "is_gk"]


def connect():
    """Соединение с хранилищем; схема создаётся при первом обращении."""
    con = sqlite3.connect(DB)
    con.executescript(SCHEMA)
    return con


def _insert_or_replace(con, table, df, cols):
    """INSERT OR REPLACE по списку колонок (идемпотентность по первичному ключу)."""
    sql = (f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
           f"VALUES ({', '.join('?' * len(cols))})")
    rows = [tuple(None if pd.isna(v) else v for v in rec)
            for rec in df[cols].itertuples(index=False, name=None)]
    con.executemany(sql, rows)


def save_raw(con, df, batch):
    """Исходные записи порции -> raw_data (INSERT OR REPLACE)."""
    d = df.copy()
    d["batch"] = batch
    for c in RAW_COLS:
        if c not in d.columns:
            d[c] = None
    _insert_or_replace(con, "raw_data", d, RAW_COLS)


def save_predictions(con, batch, df):
    """Прогнозы действующей модели -> predictions (INSERT OR REPLACE)."""
    d = df.copy()
    d["batch"] = batch
    cols = ["batch", "player", "pred_log", "pred_value_mln", "y_true_mln",
            "resid_log", "shap_top3", "model_version"]
    for c in cols:
        if c not in d.columns:
            d[c] = None
    _insert_or_replace(con, "predictions", d, cols)


def save_metrics(con, batch, metrics, processed_at=None):
    """Показатели порции -> metrics_history: одна запись на показатель."""
    rows = [(batch, processed_at, k, float(v))
            for k, v in metrics.items() if v is not None]
    con.executemany(
        "INSERT OR REPLACE INTO metrics_history (batch, processed_at, metric, value) "
        "VALUES (?, ?, ?, ?)", rows)


def log_run(con, batch, status, rows, seconds, model_version, message=""):
    """Запись в журнал запусков."""
    from datetime import datetime
    con.execute(
        "INSERT INTO runs (batch, started_at, status, rows, seconds, "
        "model_version, message) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (batch, datetime.now().isoformat(timespec="seconds"), status,
         int(rows), round(float(seconds), 2), model_version, message))


# ------------------------------------------------------------------- чтение
def read_metrics_history(con):
    return pd.read_sql("SELECT * FROM metrics_history ORDER BY rowid", con)


def read_predictions(con):
    return pd.read_sql("SELECT * FROM predictions ORDER BY rowid", con)


def read_runs(con):
    return pd.read_sql("SELECT * FROM runs ORDER BY run_id", con)


def last_metrics(con, batch=None):
    """Показатели последней (или указанной) порции как словарь."""
    if batch is None:
        r = con.execute("SELECT batch FROM metrics_history ORDER BY rowid DESC LIMIT 1")
        row = r.fetchone()
        if not row:
            return {}
        batch = row[0]
    rows = con.execute("SELECT metric, value FROM metrics_history WHERE batch = ?",
                       (batch,)).fetchall()
    return {m: v for m, v in rows}
