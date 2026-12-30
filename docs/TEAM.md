# Что проверить перед защитой

Перед [репетицией](DEFENSE.md) выберите один диалог и пройдите его вместе. Сначала определите правильный ответ по переписке, затем покажите решение трекера, прогноз модели и то, как этот пример учитывается в метрике.

Ссылки в заданиях ведут к изменениям в [истории экспериментов](https://github.com/VKlin357/DecisionTrace-NLP/commits/repro-v1/). [Инструкция по сборке](INTEGRATION.md) поможет проверить свой модуль.

## [VKlin357](https://github.com/VKlin357) · Ведение проекта, трекер и Qwen

**Почему при одинаковых словах меняется исполнитель?**

Открыть защиту первой парой из [демо](../study.html) и показать два прочтения фразы «Утверждаем». В конце вернуться к той же паре, сравнить правила с Qwen и объяснить, что даёт дообучение. [Сценарий выступления](DEFENSE.md) рассчитан на четыре минуты.

В `train.py` обучается классификатор реплик. В `web/engine.js` трекер хранит предложения отдельно от принятых решений. Через `bridge.js` эта логика доступна из Python. В `qwen.py` строится вопрос с вариантами ответа. Адаптер обучается в `extension/lora.py`, а `extension/routing.py` запускает сравнение с видимыми и скрытыми ссылками.

За общую сборку отвечают `gpu.sh` и `extension/fit.sh`. Перед сдачей проверить комплектность четырёх модулей, выполнить `node tools/trace_pair.js 1` и сверить итоговые числа в [отчёте](../report/main.pdf) с результатами команды.

1. В [демо](../demo.html) поменять согласие на отказ и проверить, какие сообщения подсвечиваются. Проследить, как [трекер хранит решение](https://github.com/VKlin357/DecisionTrace-NLP/commit/90b2a36921fd54667790400fdf0c91455fa88ffb), [различает цитату и ответ](https://github.com/VKlin357/DecisionTrace-NLP/commit/a3dd28f29fda1dc9a1f2e635821c5b09708af9c2) и [работает без ссылок](https://github.com/VKlin357/DecisionTrace-NLP/commit/0ccb12034abb04d3b9ee7f9ecbdaad536318a0c0).
2. Сравнить [первое демо](https://github.com/VKlin357/DecisionTrace-NLP/commit/5cc174e6bc4f19fe4ebf810685cea5f19c9f98da) и [экран с экспериментами](https://github.com/VKlin357/DecisionTrace-NLP/commit/9b0b89cfedd158fef314968d16648dc834e53e07). Пройти [сценарий показа](https://github.com/VKlin357/DecisionTrace-NLP/commit/f8be68d2d97a1551e8199892ddfb607a8649f8f0) в браузере без интернета.
3. Проверить, что из [отчёта](https://github.com/VKlin357/DecisionTrace-NLP/commit/ecd7d5a854fa5ada61d930139e50041c486aab9c) открывается репозиторий. Сопоставить [первую версию отчёта](https://github.com/VKlin357/DecisionTrace-NLP/commit/89c46415934b0553fb1a62573391ffae17af0f74) с [историей экспериментов](https://github.com/VKlin357/DecisionTrace-NLP/commit/d07c2655d9cd8d67b1e6c64be8a4545e5ce93c86).
4. Найти [параметры обучения LoRA](https://github.com/VKlin357/DecisionTrace-NLP/commit/b4281d64f10ac40e4d8c7f38089e0346da2fab73) и [выбранный адаптер](https://github.com/VKlin357/DecisionTrace-NLP/commit/dca3c72353666956a35130976ca6e47a73132437). Уточнить, какие шаги требуют GPU и [что можно пересчитать отдельно](https://github.com/VKlin357/DecisionTrace-NLP/commit/d23f1c386cfdf3bf4139dfc0b8295d0fe9d3ea62).
5. Сравнить [повторный запуск с сохранённым адаптером](https://github.com/VKlin357/DecisionTrace-NLP/commit/3fbef9e0f681ab92498d37c03b1e8c27dbeced4a) с [контрольным запуском на той же видеокарте](https://github.com/VKlin357/DecisionTrace-NLP/commit/4e2fd3f9b8405e171dc1d543e5fb088563350000). Записать версию Python, команды, результат и любые расхождения с инструкцией.

## [ne-olya](https://github.com/ne-olya) · Диалоги и разметка

**От диалога до эталона.** В `generate.py` и `study/routing.py` задаются два разных эксперимента. В первом меняется ответ участника, во втором меняется только адресат ответа. В `study/corpus.py` и `extension/data.py` загружаются внешние корпуса. Проверить разбиение выборок и восстановить эталоны по тексту помогают тесты данных, графа и разметки.

**Как по переписке отличить отмену договорённости от ситуации, когда решения ещё нет?**

Показать [пустую форму](DecisionTrace-32.xlsx) и объяснить, чем различаются отсутствие решения и отмена договорённости. Показать, как записываются номера подтверждающих сообщений.

1. После сдачи формы сопоставить [отдельные сценарии](https://github.com/VKlin357/DecisionTrace-NLP/commit/229884002c81a03ef7b7ec30554408a2b890a4fc), [шаблонные диалоги](https://github.com/VKlin357/DecisionTrace-NLP/commit/7098d385679190bc5aec8f98aeb80c98bd71891d) и [пары с одинаковым текстом](https://github.com/VKlin357/DecisionTrace-NLP/commit/4bb66878c128069ffcc22c7ca9993a5fb0153ee8). Выбрать пример, где ответ зависит только от ссылки на реплику.
2. Разобрать, как [тесты выявляют пропущенные варианты ответа](https://github.com/VKlin357/DecisionTrace-NLP/commit/4803c1417b5b6bc6a13230ab5d1c5a467b401d34) и как [в протоколе разделены выборки](https://github.com/VKlin357/DecisionTrace-NLP/commit/e9b8e391c5cee494efbca10b05ce1e33f057d7d0).
3. Сверить [инструкцию](https://github.com/VKlin357/DecisionTrace-NLP/commit/de8fe74d04f9c9bd40e501b2dfb6f9da2de54bc3) с [форматом Excel](https://github.com/VKlin357/DecisionTrace-NLP/commit/ef90061165580c6b6996fa75552688dc0cd4ce02). Объяснить, почему [сравнение двух разметок](https://github.com/VKlin357/DecisionTrace-NLP/commit/f29b972889ca332fdea63ee3efbb2858604716ef) и сверка одной таблицы с ключом отвечают на разные вопросы.

## [ez3nx](https://github.com/ez3nx) · RuBERT и графовые модели

**Когда для классификации двух реплик полезно знать об их соседях?**

В `encoder.py` RuBERT распознаёт тип русской реплики. В `study/network.py` модель объединяет информацию о соседних связях. В `extension/plan.py` зафиксирован план обучения. Разобрать разницу между моделью на одной паре и моделью с графом, затем сравнить результаты на STAC, MSDC и SciDTB.

1. По [инструкции запуска](REPRODUCE.md) повторить расчёты на сохранённых результатах. Сверить [граф связей](https://github.com/VKlin357/DecisionTrace-NLP/commit/abf5392cbe005242475eea1f671584fd1602ab52), [правила оценки](https://github.com/VKlin357/DecisionTrace-NLP/commit/700b85e430f96a28ea30d9437a97dd7a5c28a6e5) и [число правильных ответов STAC](https://github.com/VKlin357/DecisionTrace-NLP/commit/af5ee23eb8d88e368c6139eca8de5e426f918639).
2. Найти в `tests/test_graph.py` проверку, что эталонные метки не попадают в признаки модели.
3. Выбрать по одному примеру, где учёт соседей исправляет ошибку и где создаёт новую. Объяснить, почему выигрыш на STAC нельзя автоматически переносить на все корпуса.

## [boboxa2010](https://github.com/boboxa2010) · Сравнение моделей и разбор ошибок

**От прогноза до цифры в отчёте.** В `audit.py` сравниваются разметка и ключ. В `study/crosscheck.py` и `extension/evaluate.py` оценки пересчитываются из сохранённых прогнозов. В `study/verify.py` результат STAC сопоставляется с официальной метрикой. В `tests/test_paper.py` числа из отчёта сверяются с сохранёнными прогнозами.

**Почему модель выбрала пятницу, хотя участники чата ещё не договорились?**

На 32 диалогах совпали 30 ответов и 17 ответов вместе с точным набором реплик. Объяснить на примере, почему [эти оценки различаются](RESULTS.md#проверка-32-дополнительных-диалогов).

1. Запустить `python3 audit.py --scores`. Сверить [подсчёт правильных ответов и пар](https://github.com/VKlin357/DecisionTrace-NLP/commit/b1804e3b6df0321a1d10810748cd5dfe14f0289f) с [проверкой сохранённых прогнозов](https://github.com/VKlin357/DecisionTrace-NLP/commit/1395e926784e055db09578e1fcb72ef0b2937440).
2. Сравнить два эксперимента. В одном мы [меняем порядок вариантов ответа](https://github.com/VKlin357/DecisionTrace-NLP/commit/a19b235af7045ab870b120398b01f6f153383b7c), в другом [меняем ссылку в самом диалоге](https://github.com/VKlin357/DecisionTrace-NLP/commit/e400021f1067a8522530629eb32fd246c8036aad). Выбрать пример, на котором разница понятна без формул.
3. Подготовить ответ о том, как [совпадения между выборками](https://github.com/VKlin357/DecisionTrace-NLP/commit/2cb92ff89bf7fbf8c95fa1faf06611225ed566b5) влияют на выводы. Сопоставить [повторный расчёт метрик](https://github.com/VKlin357/DecisionTrace-NLP/commit/312e7ae4f3d2259841a250ed61484171e63064bb) с [ограничениями сравнения](https://github.com/VKlin357/DecisionTrace-NLP/commit/af81457c1ff690831d3a1764bef1ca961d090f21).
