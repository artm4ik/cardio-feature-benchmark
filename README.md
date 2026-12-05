# cardio-feature-benchmark

Воспроизводимый бенчмарк методов оценки важности признаков на кардиологических данных.

## Данные для прототипа

Используем [Heart Disease, UCI](https://archive.ics.uci.edu/dataset/45/heart+disease), подвыборку Cleveland (`processed.cleveland.data`). Основной исследователь Cleveland — Robert Detrano, M.D., Ph.D. Ссылка для цитирования датасета: [10.24432/C52P](https://doi.org/10.24432/C52P).

Файл содержит 303 наблюдения и 13 исходных признаков. В исходной метке `num` значение `0` оставляем как `0`, значения `1–4` объединяем в класс `1`. В `X` метка не попадает. В `ca` есть четыре пропуска, в `thal` — два. Загрузчик сохраняет строки с пропусками, а значения для заполнения рассчитывает пайплайн по обучающей выборке.

| Тип для пайплайна | Колонки |
| --- | --- |
| Числовые | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` |
| Категориальные | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal` |

`ca` — число крупных сосудов, окрашенных при флюороскопии (от 0 до 3 по словарю UCI). В прототипе используем его как числовой счётчик. Категориальные признаки тоже записаны числами в исходном CSV. При обучении передавайте оба списка колонок явно, чтобы пайплайн применил one-hot-кодирование к нужным столбцам.

### Скачать и проверить на Windows

Из корня репозитория в PowerShell, с Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas pytest
New-Item -ItemType Directory -Force data | Out-Null
curl.exe --fail --location --output data/processed.cleveland.data https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
Get-FileHash data/processed.cleveland.data -Algorithm SHA256
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m cardio_benchmark.data
.\.venv\Scripts\python.exe -m pytest -q tests/test_data.py
```

Ожидаемый SHA-256 исходного файла: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`. В сводке ожидаем `303` строки, `13` признаков, класс `0` — `164` строки, класс `1` — `139` строк. Команда модуля выводит количество пропусков в каждой колонке. Файл скачивается отдельно и исключён из Git.

### Вход для обучения

```python
from cardio_benchmark.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, load_cleveland

X, y = load_cleveland()
```

`load_cleveland()` возвращает `pandas.DataFrame` с исходными признаками и `pandas.Series` с бинарной целью. Сохраняет порядок строк и признаков из исходного файла. При необходимости передайте свой путь через `load_cleveland(path)`.

Для `train_random_forest` передайте `X`, `y`, `numeric_features=list(NUMERIC_FEATURES)` и `categorical_features=list(CATEGORICAL_FEATURES)`. Оба метода важности используют один обученный пайплайн и возвращают `method`, `feature`, `importance`, `rank` по исходным признакам. В прототипе используем seed `42`, тестовую долю `0.2`, для Permutation Importance — метрику ROC-AUC и 10 перестановок.
