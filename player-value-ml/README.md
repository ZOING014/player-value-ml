# player-value-ml — система оценки рыночной стоимости футболистов АПЛ

Курсовой проект: полный цикл ML-системы — от данных до мониторинга и
переобучения. Стек: **Python 3.13**, scikit-learn, CatBoost, SQLite 3.49.1.
Итоговая модель — CatBoost (глубина 4, скорость обучения 0.1,
300 итераций, L2 = 4). Все случайности зафиксированы (`random_state = 42`),
поэтому при версиях библиотек из `requirements.txt` все числа совпадают
с отчётом.

## Структура репозитория

```
player-value-ml/
├── data/raw/final.xlsx   # исходные данные: сезоны 24-25 (562) и 25-26 (537)
├── data/incoming/        # порции «новой статистики» (batch_01..04, bad, short)
├── src/                  # весь код: eda, run_pr3, run_pr4, process_batch,
│                         # retrain, features и др.
├── app/                  # панель показателей (dashboard.py) и API (api.py)
├── tests/                # автотесты API
├── requirements.txt
└── README.md
```

После запуска появятся папки `reports/` (таблицы и рисунки), `models/`
(обученные модели) и файл `data/player_value.db` (хранилище).
Полный прогон — около 10 минут.

## Как запустить (PyCharm)

1. Открыть проект в PyCharm. В терминале активировать виртуальное окружение
   и установить библиотеки:
   ```
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   (окружение `.venv` PyCharm обычно создаёт сам при первом открытии проекта;
   если его нет — File → Settings → Project → Python Interpreter → Add
   Local Interpreter → Virtualenv → OK)
2. Запустить скрипты по порядку (из корня проекта):
   ```
   python src/eda.py                     # разведочный анализ
   python src/run_pr3.py                 # обучение и выбор итоговой модели (v1)
   python src/run_pr4.py                 # проверка на отложенном сезоне 25/26
   python src/process_batch.py data/incoming/batch_01.csv
   python src/process_batch.py data/incoming/batch_02.csv
   python src/process_batch.py data/incoming/batch_03.csv
   python src/process_batch.py data/incoming/batch_04.csv
   python src/process_batch.py data/incoming/batch_bad.csv     # будет отклонена
   python src/process_batch.py data/incoming/batch_short.csv   # будет отклонена
   python src/retrain.py                 # переобучение и замена v1 -> v2
   ```
   Панель показателей и API (по желанию):
   ```
   streamlit run app/dashboard.py
   uvicorn app.api:app --port 8000       # http://localhost:8000/docs
   pytest tests/ -v                      # 5 автотестов
   ```

## Ожидаемый результат (сверка с отчётом)

| Шаг | Главное число |
|---|---|
| `run_pr3.py` | выбрана итоговая модель: MAE(log) = 0.404 ± 0.028 (кросс-валидация) |
| `run_pr4.py` | на отложенном сезоне: MAE(log) = 0.451, R² = 0.688, MdAPE = 36.3 % |
| `process_batch.py` | batch_01: MAE = 0.471, MdAPE = 38.2 %; batch_bad и batch_short — отклонены |
| `retrain.py` | новая модель v2: MAE = 0.360 против v1 0.517, `replace: true` |

## Если что-то не работает

- `ModuleNotFoundError: features` — запускать из корня проекта, а не из папки `src`;
- числа кросс-валидации не совпадают — нужна версия `scikit-learn==1.7.2`
  (от неё зависит разбиение блоков);
- `models/current.json` не найден — сначала выполните `run_pr3.py`, затем остальные шаги.
