
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))
import monitor
import storage
import quality

st.set_page_config(page_title="Оценка стоимости футболистов АПЛ",
                   layout="wide", page_icon="⚽")

st.title("Система оценки рыночной стоимости футболистов АПЛ")


try:
    cur = json.loads((_ROOT / "models" / "current.json").read_text(encoding="utf-8"))
    version = cur["version"]
    previous = cur.get("previous")
    cap = f"Действующая модель: {version}"
    if previous:
        cap += f" (предыдущая: {previous})"
    st.caption(cap)
except Exception:
    st.warning("models/current.json не найден — сначала запустите ПР3 (README, шаг 2)")
    st.stop()

con = storage.connect()
hist = storage.read_metrics_history(con)
preds = storage.read_predictions(con)
runs = storage.read_runs(con)

if hist.empty:
    st.info("Хранилище пусто: обработайте первую порцию — "
            "`python src/process_batch.py data/incoming/batch_01.csv`")
    st.stop()

wide = hist.pivot(index="batch", columns="metric", values="value")
cur_m, prev_m = wide.iloc[-1], (wide.iloc[-2] if len(wide) > 1 else None)


c = st.columns(4)


def _delta(key, fmt, inverse=False):
    if prev_m is None or key not in prev_m or key not in cur_m:
        return None
    d = cur_m[key] - prev_m[key]
    if inverse:
        d = -d
    return fmt.format(d)


c[0].metric("MdAPE по лиге (K1)", f"{cur_m['mdape_pct']:.1f} %",
            _delta("mdape_pct", "{:+.1f} п. п.", inverse=True))
c[1].metric("MAE(log)", f"{cur_m['mae_log']:.3f}",
            _delta("mae_log", "{:+.3f}", inverse=True))
c[2].metric("Медианная оценка", f"{cur_m['median_pred_mln']:.1f} млн €",
            _delta("median_pred_mln", "{:+.1f} млн €"))
c[3].metric("Записей в порции", f"{int(cur_m['n'])}",
            _delta("n", "{:+.0f}"))


prev_dict = prev_m.to_dict() if prev_m is not None else None
warns = monitor.check_thresholds(cur_m.to_dict(), prev_dict)
st.subheader("Предупреждения мониторинга")
if not warns:
    st.success("Нарушений порогов нет: качество в пределах порогов приёмки, "
               "PSI важнейших признаков вне зоны предупреждения.")
else:
    for w in warns:
        (st.error if w.startswith("СИГНАЛ") else st.warning)(w)


st.subheader("Динамика качества: действующая модель и кандидат (теневой режим)")
st.line_chart(wide[["mae_log", "cand_mae_log"]].rename(
    columns={"mae_log": "действующая", "cand_mae_log": "кандидат (A2)"}))


st.subheader("Дрейф важнейших признаков (PSI относительно обучения)")
psi_cols = ["psi_Age", "psi_xg_xa_productivity", "psi_min"]
psi_df = wide[psi_cols].rename(columns={"psi_Age": "возраст",
                                        "psi_xg_xa_productivity": "xG + xA",
                                        "psi_min": "минуты"})
st.bar_chart(psi_df)
st.caption("зона предупреждения 0.10–0.25; сигнал переобучения — выше 0.25")


st.subheader("Топ-10 недооценённых игроков (прогноз модели выше рынка)")
if not preds.empty and "y_true_mln" in preds.columns:
    top = preds.copy()
    clubs = pd.read_sql_query("SELECT batch, player, club FROM raw_data", con)
    top = top.merge(clubs, on=["batch", "player"], how="left")
    top["проверка"] = (top["club"].str.split("/").str[0].str.strip()
                       .isin(quality.NEW_CLUBS_2526)
                       .map({True: "новый клуб: проверить вручную", False: ""}))
    top["недооценён, млн €"] = (top["pred_value_mln"] - top["y_true_mln"]).round(1)
    top = top.nlargest(10, "недооценён, млн €")[
        ["player", "batch", "pred_value_mln", "y_true_mln",
         "недооценён, млн €", "shap_top3", "model_version", "проверка"]]
    top = top.rename(columns={"player": "игрок", "batch": "порция",
                              "pred_value_mln": "прогноз, млн €",
                              "y_true_mln": "рынок, млн €",
                              "shap_top3": "три причины (SHAP)",
                              "model_version": "версия"})
    st.dataframe(top, use_container_width=True)
    st.caption("главная причина оценки — SHAP; строки игроков новых клубов "
               "помечены в столбце «проверка» (ограничение паспорта)")


st.subheader("K4: стоимость составов клубов (сумма прогнозных оценок)")
if not preds.empty:
    k4 = preds.merge(pd.read_sql_query("SELECT batch, player, club FROM raw_data", con),
                     on=["batch", "player"], how="left")
    k4 = k4.sort_values("batch").drop_duplicates("player", keep="last")
    k4["клуб"] = k4["club"].str.split("/").str[0].str.strip()
    k4 = (k4.groupby("клуб").agg(**{"игроков в базе": ("player", "count"),
                                    "K4, млн €": ("pred_value_mln", "sum")})
            .round(1).sort_values("K4, млн €", ascending=False).head(10))
    st.dataframe(k4, use_container_width=True)
    st.caption("по накопленным порциям; с каждой новой порцией состав заполняется полнее")


st.subheader("Журнал запусков")
st.dataframe(runs.rename(columns={
    "run_id": "№", "batch": "порция", "started_at": "время", "status": "статус",
    "rows": "записей", "seconds": "секунд", "model_version": "версия",
    "message": "сообщение"}), use_container_width=True)
con.close()
