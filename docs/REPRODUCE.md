# Как проверить результаты

Чтобы посмотреть примеры, откройте [demo.html](../demo.html), [study.html](../study.html) или [transfer.html](../transfer.html) из распакованного архива. Для них достаточно браузера. Все команды ниже запускайте из корня проекта в обычном режиме Python, без флага `-O`.

Для выполнения всех команд возьмите [полную сборку repro-v2](https://github.com/VKlin357/DecisionTrace-NLP/archive/refs/tags/repro-v2.zip) или [откройте тег в отдельной папке](INTEGRATION.md). Исходные протоколы из отчёта сохранены в истории тега.

## 1. Что можно проверить без видеокарты

Для начала нужен только Python 3.10 или новее. Тесты сверяют сохранённые ответы с таблицами отчёта, проверяют разбиение данных и логику трекера.

```bash
python3 -m unittest discover -s tests -v
```

В свежей копии без корпусов DISRPT тесты с проверкой исходных строк будут пропущены. Если хотите выполнить все тесты, загрузите исходные файлы по инструкциям в разделах 2, 5 и 6. Загружать веса моделей для этого не нужно.

Чтобы проверить целостность данных и прогнозов, выполните три команды. На Linux можно заменить `shasum -a 256` на `sha256sum`.

```bash
shasum -a 256 -c checksums.txt
shasum -a 256 -c results/v2/checksums.txt
shasum -a 256 -c results/extension/checksums.txt
```

Пересобрать три страницы можно с помощью Python. Для проверки логики демо и ответов на всех 160 парах понадобится Node.js 22.

```bash
python3 build.py
python3 -m study.explorer
python3 -m transfer.build
node tests/tracker.js
node tests/explorer.js
```

## 2. Как сверить метрики с оценщиком DISRPT

Используется [английский STAC](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/eng.sdrt.stac) из выпуска 2025 года. Авторы исходного корпуса — Asher и соавторы, [статья 2016 года](https://aclanthology.org/L16-1432/). Разбиение и общие метки взяты из [Braud et al., 2025](https://aclanthology.org/2025.disrpt-1.1/). Условия использования корпуса указаны в [описании STAC](https://github.com/disrpt/latest/blob/main/data/eng.sdrt.stac/README.md), лицензия [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). В файле `stac_rows.json` сохранены номера строк, идентификаторы документов, исходные общие метки и наши прогнозы. Для этих производных данных действуют те же условия. Тексты реплик и имена игроков в архив не включены.

В отдельном окружении Python 3.12 выполните следующие команды с доступом к PyPI и GitHub.

```bash
python3 -m pip install numpy==2.2.6 scikit-learn==1.7.2
python3 -m study.verify
python3 -m study.crosscheck
python3 -m unittest discover -s tests -v
```

Модуль проверит шесть исходных файлов и [официальный скрипт](https://github.com/disrpt/sharedtask2025/blob/502127398142a368840d0bde79aa5c6dec0ab642/utils/disrpt_eval_2024.py) по SHA-256. Год 2024 в названии скрипта сохранён из релиза организаторов. Затем он проверит соответствие каждой строки, удалит исходную метку и подставит предсказание вместо общей метки и вызовет оценщик для задачи R. Исходная таблица не меняется. Результат сравнивается с сохранённым `official.json`.

Программа `study.crosscheck` отдельно восстанавливает англоязычные прогнозы, проверяет возможное пересечение данных, запускает контрольные примеры и оценивает чувствительность к выбору моделей и игр. Подробнее в [описании проверки](AUDIT.md). Для сопоставления с архивом можно выполнить `python3 -m study.crosscheck > cache/recheck.json && diff results/audit.json cache/recheck.json`.

Для полного пересчёта из оценок классов установите также Node.js 22, например `python3 -m pip install nodejs-wheel==22.20.0`. В рабочей копии запустите `python3 -m study.score`. Команда обновит вычисляемые результаты в `results/v2`. Она считает доверительные интервалы, заново запускает переходы трекера и не требует PyTorch. Скрипты `evaluate.py` и `ablate.py` отдельно пересчитывают первую серию русских экспериментов.

## 3. Как повторить обучение на RTX A5000

На чистом сервере использовались Linux, Python 3.12, RTX A5000 24 ГБ и образ `runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404`. Нужен доступ к PyPI, Hugging Face и GitHub. Все три энкодера и их ревизии указаны в [run.py](https://github.com/VKlin357/DecisionTrace-NLP/blob/repro-v2/study/run.py). Установку зависимостей выполняют сами сценарии. Используйте отдельную рабочую копию.

```bash
python3 -m venv --system-site-packages /workspace/dt-env
source /workspace/dt-env/bin/activate
bash study/fit.sh
python -m study.score
python -m study.explorer
python -m study.verify
```

При обычном запуске скрипт переносит результаты второй серии в отдельную папку `cache-run.*` и обучает все 12 моделей заново. При обрыве собственного запуска можно продолжить обучение оставшихся моделей командой `bash study/fit.sh --resume`. Завершённые запуски при этом пропускаются. Время, значения весов и метрики могут различаться в другой среде. Контрольные суммы исходного архива относятся к приложенным файлам.

Для повторения первой серии отдельно выполните `bash gpu.sh` и `python build.py`. Сценарий сохраняет предыдущие результаты первой серии, обучает линейную модель и одноходовый RuBERT, выполняет три эксперимента с Qwen3-8B по 512 вопросов каждый. Для генерации русских пар с нуля предусмотрены `python generate.py` и `python -m study.routing`. Файл `data/challenge.txt` создан отдельно.

## 4. Как собрать PDF отчёта

Для воспроизведения PDF выполните `cd report && tectonic main.tex`. Используйте шрифт Times New Roman или Libertinus Serif с кириллицей. Ссылка на код хранится в `code.tex`, план ролей в `team.tex`. Таблицы статьи отражают зафиксированный эксперимент. При собственном повторном обучении они автоматически не изменяются.

## 5. Эксперименты на H100 и дообучение Qwen

[Протокол](../extension/PROTOCOL.md) зафиксирован до обучения в версии [`e9b8e39`](https://github.com/VKlin357/DecisionTrace-NLP/commit/e9b8e391c5cee494efbca10b05ce1e33f057d7d0). Проверки одинаковых слов с переставленными ссылками и повторная оценка исходного Qwen на H100 добавлены отдельно до соответствующих запусков. Результаты исходной серии на A5000 сохранены в `results/v2`. В новой серии использовали H100 80 ГБ, PyTorch 2.8.0, Python 3.12 и смешанную точность BF16. Компоненты запускались параллельно на одном устройстве, когда позволяла память. Скрипт воспроизведения выполняет их последовательно.

### Проверка сохранённых ответов

Из корня архива, в окружении с NumPy и scikit-learn из раздела 2, выполните команды ниже. Для первого скачивания данных нужен доступ к GitHub. Базовые модели и CUDA не используются.

```bash
shasum -a 256 -c results/extension/checksums.txt
python3 -m extension.data
python3 -m extension.evaluate
python3 -m extension.overlap
python3 -m unittest discover -s tests -v
python3 -m study.explorer
node tests/explorer.js
```

Команда `extension.data` проверяет SHA-256 исходных данных. Для двух дополнительных корпусов используются [Minecraft](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/eng.sdrt.msdc) и [SciDTB](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/eng.dep.scidtb). Корпусные тексты в архив не включены. Условия исходных наборов см. в описаниях авторов. В `results/extension` лежат оценки классов с сохранённым порядком строк. Файл `checksums.txt` охватывает 30 файлов с сервера. Вычисляемые локально сводки и вывод оценщика в него не входят.

Оценка сверяет ревизии, размерности, допустимые цифры, хеш каждого вопроса и выбор эпохи. Для русских вопросов выбирается первый максимум среди допустимых цифр, как при обучении. Заново создаются `summary.json` и файлы `official_*.json` для трёх основных графовых ансамблей. Скрипт `extension.overlap` сравнивает тексты и локальные числовые признаки с обучением. Он не меняет основную оценку. При повторном обучении исходные опубликованные цифры в статье остаются фиксированными.

### Повторная загрузка адаптера

На отдельной машине с CUDA и доступом к Hugging Face из корня проекта установите зависимости. Нужны веса [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Они занимают около 16 ГБ на диске.

```bash
python -m pip install -r extension/requirements.txt
python -m extension.replay
```

Адаптер включён в [комплект](../results/extension/adapter/README.md). При проверке перед выключением сервера совпали все 1 264 вектора оценок. При повторной проверке скрипт создаёт `replay_new.json`, сохраняя исходный протокол `replay.json`. Отличия из-за численной точности на другом оборудовании возможны.

### Как заново обучить модели

В отдельной копии на CUDA-сервере с чистым окружением запустите следующие команды.

```bash
bash extension/fit.sh
python -m extension.evaluate
python -m extension.overlap
python -m study.explorer
```

При первом старте прежние результаты переносятся в отдельную папку `cache-run.*`. После прерывания используйте `bash extension/fit.sh --resume`. Завершённые запуски пропускаются. Для сравнения с прежними прогнозами нужны исходные `results/v2/stac_rows.json`, `results/qwen.jsonl`, `results/reverse.jsonl` и файлы `results/*_predictions.json` из поставки. Они не требуются собственно при обучении. Для пересчёта статьи и независимой проверки используйте неизменённую копию поставки.

<a id="transfer"></a>
## 6. Незнакомые пары в Minecraft и два корпуса RST

[Протокол](../transfer/PROTOCOL.md) · [Методика и выводы](TRANSFER.md) · [38 запусков](TRANSFER_RUNS.md)

### Проверка сохранённых прогнозов

Используйте распакованный архив repro-v2. Из его корня в окружении Python 3.12 с NumPy и scikit-learn из раздела 2 выполните команды ниже. Первая команда загружает только файлы отношений DISRPT и официальный скрипт. Для последующих запусков достаточно локального кеша.

```bash
python3 -m transfer.data
python3 -m transfer.archive > cache/original_msdc.json
python3 -m transfer.evaluate > cache/transfer.json
python3 -m unittest discover -s tests -p test_transfer.py -v
python3 -m transfer.build
```

[Ревизия и SHA-256](../transfer/data.py) фиксируют входные данные. Файлы [MSDC](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/eng.sdrt.msdc), [RRT](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/rus.rst.rrt) и [STS](https://github.com/disrpt/sharedtask2025/tree/502127398142a368840d0bde79aa5c6dec0ab642/data/eng.rst.sts) доступны на условиях соответствующих авторов. В комплекте нет текстов этих корпусов. В каждом файле `raw/*.json.gz` сохранены ревизия модели, классы, история пяти эпох, индексы и выходы сети до softmax. [Контрольные суммы](../results/transfer/raw/raw.sha256) относятся к распакованным JSON.

Скрипт оценки сверяет 38 выгрузок, заново определяет лучшую эпоху по dev, проверяет соответствие индексов строкам и пересчитывает точность семи ансамблей скриптом DISRPT. В отчёте интервал относится к разнице между нашими моделями. В `contrasts.no_links` поле `pair` означает число верных ответов контрольного графа без соседей. Модель получает признаки из белого списка полей. Проверка заменяет метки на контрольные строки и сверяет, что входные данные сети остаются прежними.

Команда сборки читает зафиксированную [сводку](../results/transfer/summary.json) и [исходный анализ](../results/transfer/original_msdc.json). Она формирует автономную HTML-страницу, таблицу запусков и график в LaTeX. В тесте без зависимостей Python отдельно пересчитывает метки семи ансамблей и сверяет SHA-256. При наличии корпусов тест сверяет также все метрики с эталонной разметкой.

### Новое обучение на GPU

Используйте отдельную свежую копию repro-v2 в Linux с Python 3.12, PyTorch 2.8 и CUDA. Мы запускали четыре процесса на одной NVIDIA H100 NVL с BF16. Для меньшей памяти оставьте один процесс. Перенос сохранённых результатов защищает их от перезаписи. Повторный запуск в этой же копии после прерывания допускает `bash transfer/fit.sh --resume`.

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
mkdir -p cache
mv results/transfer cache/reference-transfer
WORKERS=1 bash transfer/fit.sh
python -m transfer.evaluate --folder results/transfer > cache/retrained.json
```

Результат нового обучения может отличаться из-за численной точности и среды исполнения. Для сверки статьи используйте исходные выгрузки. Повторное обучение не меняет PDF.
