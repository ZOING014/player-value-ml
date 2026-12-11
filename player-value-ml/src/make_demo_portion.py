# -*- coding: utf-8 -*-
"""Демонстрационные порции для проверки реакции системы на плохие данные.

    python src/make_demo_portion.py

Создаёт два файла в data/incoming/:
- batch_bad.csv  — batch_01 (135 записей) с 18 записями, затронутыми
  блокирующими нарушениями Д1 (пустые и дублирующиеся имена) и Д3
  (неположительная стоимость), плюс единичные нарушения Д2/Д4/Д5/Д6/Д7;
- batch_short.csv — первые 60 записей batch_01: отклоняется проверкой Q8
  (менее 100 записей).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

IN = F.ROOT / "data" / "incoming"
src = pd.read_csv(IN / "batch_01.csv")

bad = src.copy().reset_index(drop=True)
# Д1: 4 записи — дубликаты имени (строки 1–4 копируют строку 0)...
for i in range(1, 5):
    bad.loc[i, "player"] = bad.loc[0, "player"]
# ...и 4 записи с пустым именем (строки 5–8); всего Д1 затрагивает 8 записей
for i in range(5, 9):
    bad.loc[i, "player"] = ""
# Д3: 10 записей с неположительной стоимостью (строки 10–19)
for i in range(10, 20):
    bad.loc[i, "market_value_mln"] = float(-i if i % 2 else 0)
# итого блокирующими проверками затронуто 4 + 4 + 10 = 18 записей;
# одиночные неблокирующие нарушения (находятся, записи исключаются)
bad.loc[30, "Age"] = 50            # Д2
bad.loc[31, "mp"] = 40             # Д4
bad.loc[32, "position"] = "XY"     # Д5
bad.loc[33, "club"] = "Real Madrid"  # Д6 (клуб вне списка сезона)
bad.loc[34, "crdy"] = 25           # Д7
bad.to_csv(IN / "batch_bad.csv", index=False)
print(f"batch_bad.csv: {len(bad)} записей (18 затронуты Д1/Д3 — блокировка, "
      "5 — Д2/Д4/Д5/Д6/Д7, исключение)")

short = src.head(60)
short.to_csv(IN / "batch_short.csv", index=False)
print(f"batch_short.csv: {len(short)} записей (меньше 100 — блокировка Q8)")
