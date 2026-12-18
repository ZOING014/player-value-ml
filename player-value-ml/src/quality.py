import numpy as np
import pandas as pd

POSITIONS = {"GK", "CB", "LB", "RB", "DM", "CM", "AM", "LW", "RW",
             "ST", "LWB", "RWB", "LM", "RM"}
NEW_CLUBS_2526 = {"Burnley", "Leeds United", "Sunderland"}
MIN_ROWS = 100


BLOCKING = {"Д1", "Д3", "Q8"}


def _numeric(df):
    """Текст в числовом столбце превращается в пропуск и попадает в отчёт."""
    df = df.copy()
    for c in ("Age", "mp", "min", "crdy", "crdr", "market_value_mln"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def season_clubs(src, sheet="25-26"):

    df = pd.read_excel(src, sheet_name=sheet)
    return sorted(df["club"].astype(str).str.split("/").str[0].str.strip().unique())


def _club_main(df):
    return df["club"].astype(str).str.split("/").str[0].str.strip()


def check_quality(df, clubs=None, labeled=True, min_rows=MIN_ROWS):

    df = _numeric(df)
    if "player" not in df.columns:
        raise ValueError("в порции нет столбца player")
    club = _club_main(df) if "club" in df.columns else pd.Series([""] * len(df))
    has_value = "market_value_mln" in df.columns and labeled

    d1 = int(df["player"].isna().sum() + (df["player"].astype(str).str.strip() == "").sum()
             + df["player"].duplicated().sum())
    d3 = int((~(df["market_value_mln"] > 0)).sum()) if has_value else 0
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
                 | (df["crdy"] < 0) | (df["crdr"] < 0)
                 | df["crdy"].isna() | df["crdr"].isna()).sum()), False),
        "Q8 размер порции >= 100 записей": (int(bool(q8)), True),
    }
    rep = {k: {"violations": int(v), "blocking": bool(b)}
           for k, (v, b) in checks.items()}
    ok = not any(r["violations"] and r["blocking"] for r in rep.values())
    return {"ok": ok, "rows": len(df), "checks": rep}


def failed(report):

    out = []
    for k, v in report["checks"].items():
        if v["violations"]:
            mark = "[блокирует] " if v["blocking"] else ""
            out.append(f"{mark}{k}: {v['violations']}")
    return out


def exclude_violations(df, clubs=None):

    df = _numeric(df)
    age = df["Age"].astype(float)
    mp, mn = df["mp"].astype(float), df["min"].astype(float)
    bad = (~age.between(14, 45)
           | ~mp.between(0, 38)
           | (mn > mp * 90 + 200) | (mn > 4000)
           | ~df["position"].astype(str).str.strip().str.upper().isin(POSITIONS)
           | (df["crdy"] > 20) | (df["crdr"] > 5)
           | (df["crdy"] < 0) | (df["crdr"] < 0)
           | df["crdy"].isna() | df["crdr"].isna())
    bad = bad.fillna(True)
    return df.loc[~bad].copy(), int(bad.sum())
