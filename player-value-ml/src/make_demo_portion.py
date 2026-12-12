import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F

IN = F.ROOT / "data" / "incoming"
src = pd.read_csv(IN / "batch_01.csv")

bad = src.copy().reset_index(drop=True)

for i in range(1, 5):
    bad.loc[i, "player"] = bad.loc[0, "player"]

for i in range(5, 9):
    bad.loc[i, "player"] = ""

for i in range(10, 20):
    bad.loc[i, "market_value_mln"] = float(-i if i % 2 else 0)
bad.loc[30, "Age"] = 50
bad.loc[31, "mp"] = 40
bad.loc[32, "position"] = "XY"
bad.loc[33, "club"] = "Real Madrid"
bad.loc[34, "crdy"] = 25
bad.to_csv(IN / "batch_bad.csv", index=False)
print(f"batch_bad.csv: {len(bad)} записей (18 затронуты Д1/Д3 — блокировка, "
      "5 — Д2/Д4/Д5/Д6/Д7, исключение)")

short = src.head(60)
short.to_csv(IN / "batch_short.csv", index=False)
print(f"batch_short.csv: {len(short)} записей (меньше 100 — блокировка Q8)")
