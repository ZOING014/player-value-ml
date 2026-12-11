# -*- coding: utf-8 -*-
"""Проверки качества данных Д1–Д7 + Q8 (план ПР2, таблица 1.3 отчёта).

Реакции при нарушениях (ПР2):
- блокирующая  — порция не обрабатывается вообще (Д1, Д3, Q8);
- исключающая  — затронутые записи исключаются, остальные обрабатываются (Д2, Д4, Д5, Д7);
- предупреждающая — порция обрабатывается, предупреждение выводится на панель (Д6).

Список клубов Д6 параметризован по сезону (фикс по итогам ПР4): клубы,
новые для модели (Burnley, Leeds, Sunderland в 25/26), проходят проверку,
если входят в список клубов сезона; мониторинг «новых клубов» ведётся
отдельно на уровне модели (monitor.py).
"""
import numpy as np
import pandas as pd

POSITIONS = {"GK", "CB", "LB", "RB", "DM", "CM", "AM", "LW", "RW",
             "ST", "LWB", "RWB", "LM", "RM"}          # 14 позиций АПЛ
NEW_CLUBS_2526 = {"Burnley", "Leeds United", "Sunderland"}  # новички лиги 25/26
MIN_ROWS = 100                                         # Q8: минимальный размер порции

# блокирующие / исключающие / предупреждающие
BLOCKING = {"Д1", "Д3", "Q8"}


def season_clubs(src, sheet="25-26"):
    """Список клубов сезона — параметр проверки Д6."""
    df = pd.read_excel(src, sheet_name=sheet)
    return sorted(df["club"].astype(str).str.split("/").str[0].str.strip().unique())


def _club_main(df):
    return df["club"].astype(str).str.split("/").str[0].str.strip()


def check_quality(df, clubs=None, labeled=True, min_rows=MIN_ROWS):
    """Отчёт о качестве порции. clubs — список клубов сезона (None = без списка)."""
    df = df.copy()
    if "player" not in df.columns:
        raise ValueError("в порции нет столбца player")
    club = _club_main(df) if "club" in df.columns else pd.Series([""] * len(df))
    has_value = "market_value_mln" in df.columns and labeled

    d1 = int(df["player"].isna().sum() + (df["player"].astype(str).str.strip() == "").sum()
             + df["player"].duplicated().sum())
    d3 = int((df["market_value_mln"].astype(float) <= 0).sum()) if has_value else 0
    q8 = max(0, min_rows - len(df)) if len(df) < min_rows else 0

    checks = {
        "Д1 player непустой и уникальный": (d1, True),
        "Д2 Age целое 14–45": (int((~df["Age"].astype(float).between(14, 45)).sum()), False),
        "Д3 market_value_mln > 0": (d3, True),
        "Д4 mp 0–38; min <= mp×90+200; min <= 4000": (
            int(((~df["mp"].astype(float).between(0, 38))
                 | (df["min"].astype(float) > df["mp"].astype(float) * 90 + 200)
                 | (df["min"].astype(float) > 4000)).sum()), False),
        "Д5 position из 14 позиций": (
            int((~df["position"].astype(str).str.strip().str.upper()
                 .isin(POSITIONS)).sum()), False),
        "Д6 club из списка клубов сезона": (
            int((club.isin(["", "nan"]) | (~club.isin(clubs) if clubs else False)).sum()), False),
        "Д7 crdy<=20, crdr<=5, целые >= 0": (
            int(((df["crdy"] > 20) | (df["crdr"] > 5)
                 | (df["crdy"] < 0) | (df["crdr"] < 0)).sum()), False),
        "Q8 размер порции >= 100 записей": (int(bool(q8)), True),
    }
    rep = {k: {"violations": int(v), "blocking": bool(b)}
           for k, (v, b) in checks.items()}
    ok = not any(r["violations"] and r["blocking"] for r in rep.values())
    return {"ok": ok, "rows": len(df), "checks": rep}


def failed(report):
    """Перечень нарушенных проверок — в журнал запусков (для статуса rejected)."""
    out = []
    for k, v in report["checks"].items():
        if v["violations"]:
            mark = "[блокирует] " if v["blocking"] else ""
            out.append(f"{mark}{k}: {v['violations']}")
    return out


def exclude_violations(df, clubs=None):
    """Исключение записей по Д2/Д4/Д5/Д7 (столбец y остаётся, если есть)."""
    df = df.copy()
    age = df["Age"].astype(float)
    mp, mn = df["mp"].astype(float), df["min"].astype(float)
    bad = (~age.between(14, 45)
           | ~mp.between(0, 38)
           | (mn > mp * 90 + 200) | (mn > 4000)
           | ~df["position"].astype(str).str.strip().str.upper().isin(POSITIONS)
           | (df["crdy"] > 20) | (df["crdr"] > 5)
           | (df["crdy"] < 0) | (df["crdr"] < 0))
    bad = bad.fillna(True)
    return df.loc[~bad].copy(), int(bad.sum())
