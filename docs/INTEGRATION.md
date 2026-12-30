# Как запустить проект

Все модули, тесты и результаты доступны в [полной сборке repro-v2](https://github.com/VKlin357/DecisionTrace-NLP/archive/refs/tags/repro-v2.zip). Распакуйте архив и откройте `demo.html`, `study.html` или `transfer.html`. Если уже есть клон проекта, откройте полную версию в отдельной папке. Текущие файлы в `main` останутся на месте.

```bash
git fetch origin tag repro-v2
git worktree add --detach ../DecisionTrace-repro repro-v2
cd ../DecisionTrace-repro
python3 tools/check_modules.py --exact
```

[Список файлов](../tools/modules.json) содержит SHA-256 для каждого из 44 исходников базовой версии. Скрипт проверяет файлы локально. Параметр `--exact` также проверяет совпадение с зафиксированной версией. Для одного модуля используйте команду из таблицы.

| Модуль | Файлов | Проверка |
|---|---:|---|
| Трекер, Qwen и демо | 20 | `python3 tools/check_modules.py --module VKlin357` |
| Данные и разметка | 8 | `python3 tools/check_modules.py --module ne-olya` |
| RuBERT и графовые модели | 9 | `python3 tools/check_modules.py --module ez3nx` |
| Аудит и оценка моделей | 7 | `python3 tools/check_modules.py --module boboxa2010` |

Код новой серии экспериментов находится в [transfer](../transfer/). Прогнозы проверяет [test_transfer.py](../tests/test_transfer.py). Проверка 44 файлов относится только к исходным модулям.

## Как добавить свой модуль в main

1. Примите приглашение в [DecisionTrace-NLP](https://github.com/VKlin357/DecisionTrace-NLP) под своим аккаунтом. Если ранее клонировали проект, сохраните локальные изменения и проверьте актуальность своей ветки.
2. Распакуйте свой архив и откройте `START.html`. Проверьте содержимое своего модуля и пути. В папках `study`, `extension` и `tests` у каждого участника свои файлы.
3. Перетащите содержимое `files` на [страницу загрузки](https://github.com/VKlin357/DecisionTrace-NLP/upload/main). Сохраните вложенность папок. Например, путь к тесту начинается с `tests/`. Сам ZIP, папку `files`, `START.html` и заполненные таблицы оставьте у себя.
4. Опишите перенос модуля в сообщении коммита. Свои изменения внесите отдельно, указав, что вы проверили. Если видите уже загруженные версии файлов, сравните их перед сохранением.

## После сборки

```bash
python3 tools/check_modules.py
python3 -m unittest discover -s tests -v
node tests/tracker.js
node tests/explorer.js
node tools/trace_pair.js 1
```

Для последних трёх команд нужен Node.js 22 или новее. Некоторые тесты используют внешние корпуса DISRPT. Без них эти проверки пропускаются. [Инструкция по загрузке корпусов и повторению экспериментов](REPRODUCE.md).
