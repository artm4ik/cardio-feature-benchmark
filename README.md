# cardio-feature-benchmark

## Streamlit-интерфейс сравнения

Светлый интерфейс для сравнения рейтингов важности признаков MDI и Permutation Importance. Экран показывает ROC-AUC, коэффициент Спирмена, два ранга рядом, разницу рангов и график. Результат текущего запуска можно скачать в CSV без повторного обучения.

### Требования и установка

Проект рассчитан на Python 3.12.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

PowerShell без активации окружения:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Запуск

Из корня репозитория:

```bash
python -m streamlit run app.py
```

В PowerShell:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

До появления командного модуля `src/cardio_benchmark/benchmark.py` интерфейс работает в явно отмеченном режиме «Учебный пример» на трёх признаках. После интеграции приложение автоматически импортирует `run_benchmark(config)`.

### Контракт `run_benchmark`

Функция получает конфигурацию со значениями `seed`, `test_size`, `n_repeats`, `metric` и возвращает словарь:

```python
{
    "roc_auc": 0.864,
    "spearman": 0.5,  # либо None
    "config": {
        "seed": 42,
        "test_size": 0.2,
        "n_repeats": 10,
        "metric": "roc_auc",
    },
    "rankings": [
        {"method": "mdi", "feature": "thalach", "importance": 0.42, "rank": 1.0},
        {"method": "permutation", "feature": "thalach", "importance": 0.14, "rank": 2.0},
    ],
}
```

Оба метода должны содержать одинаковый набор исходных признаков. Ранг 1 означает самую высокую важность; равные оценки могут иметь дробный средний ранг. На экране длинный `rankings` преобразуется в широкую таблицу, а скачиваемый CSV сохраняет исходные колонки `method,feature,importance,rank`.

### Сценарий проверки и живого демо

1. Открыть сайт и проверить, какой источник данных указан в боковой панели.
2. Оставить seed 42, отложенную долю 0.2 и 10 перестановок.
3. Нажать «Запустить сравнение» и дождаться сообщения об успешном завершении.
4. Сравнить ROC-AUC, Спирмена, таблицу и график двух методов. Ранг 1 должен быть подписан как самый высокий.
5. Скачать CSV и проверить колонки `method,feature,importance,rank`.
6. Повторно скачать CSV: новый расчёт запускаться не должен.

Автоматическая проверка:

```bash
python -m unittest discover -s tests -v
```

Для финальной репетиции сценарий нужно повторить после подключения общего API на реальном Cleveland и попросить другого участника пройти его без подсказок.
