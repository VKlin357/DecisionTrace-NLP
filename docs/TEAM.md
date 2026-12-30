# Что проверить перед защитой

Перед [репетицией](DEFENSE.md) выберите один диалог и пройдите его вместе. Сначала определите правильный ответ по переписке, затем покажите решение трекера, прогноз модели и то, как этот пример учитывается в метрике.

Ниже приведены задачи по проверке модулей. Ссылки внутри шагов ведут к исходным изменениям в DecisionTrace. [Инструкция по сборке](INTEGRATION.md) объясняет, какие файлы уже загружены.

## [VKlin357](https://github.com/VKlin357) · Ведение проекта, трекер и Qwen

**Почему при одинаковых словах меняется исполнитель?**

Открыть защиту первой парой из [демо](../study.html) и показать два прочтения фразы «Утверждаем». В конце вернуться к той же паре, сравнить правила с Qwen и объяснить, что даёт дообучение. [Сценарий выступления](DEFENSE.md) рассчитан на четыре минуты.

В `train.py` обучается классификатор реплик. В `web/engine.js` трекер хранит предложения отдельно от принятых решений. Через `bridge.js` эта логика доступна из Python. В `qwen.py` строится вопрос с вариантами ответа. Адаптер обучается в `extension/lora.py`, а `extension/routing.py` запускает сравнение с видимыми и скрытыми ссылками.

За общую сборку отвечают `gpu.sh` и `extension/fit.sh`. Перед сдачей проверить комплектность четырёх модулей, выполнить `node tools/trace_pair.js 1` и сверить итоговые числа в [отчёте](../report/main.pdf) с результатами команды.

1. В [демо](../demo.html) поменять согласие на отказ и проверить, какие сообщения подсвечиваются. Проследить, как [трекер хранит решение](https://github.com/VKlin357/DecisionTrace/commit/ef828f0404c94528aa1d0d8af7553427bf37ca3a), [различает цитату и ответ](https://github.com/VKlin357/DecisionTrace/commit/40bca4f3d2afc2d6525ba05d7c6960de0d1b2b77) и [работает без ссылок](https://github.com/VKlin357/DecisionTrace/commit/bda0bf63db324a06d61fd1909213edf751091cdf).
2. Сравнить [первое демо](https://github.com/VKlin357/DecisionTrace/commit/91216570b371cd17daeaddb6b0b0147039c85656) и [экран с экспериментами](https://github.com/VKlin357/DecisionTrace/commit/511c9c13dc040e86b315169adeac04dc1633b9cf). Пройти [сценарий показа](https://github.com/VKlin357/DecisionTrace/commit/3c0c1549883085db34801a91e76e4202f6480fdf) в браузере без интернета.
3. Проверить, что из [отчёта](https://github.com/VKlin357/DecisionTrace/commit/20011cae2888484e381ff6774ca09930d4ba5c1d) открывается репозиторий. Сопоставить [первую версию отчёта](https://github.com/VKlin357/DecisionTrace/commit/e389151caa40512cd88649e97654f5a7a389aa83) с [историей экспериментов](https://github.com/VKlin357/DecisionTrace/commit/4125fd806d4188ecd6570fff01730b5a4431b303).
4. Найти [параметры обучения LoRA](https://github.com/VKlin357/DecisionTrace/commit/075d043b5a8f457444374f64f8550f81b28eafb2) и [выбранный адаптер](https://github.com/VKlin357/DecisionTrace/commit/10537df97fd8e6455ed2baa1d6ce25ce268e03a1). Уточнить, какие шаги требуют GPU и [что можно пересчитать отдельно](https://github.com/VKlin357/DecisionTrace/commit/1d583bdcffc98aed3ba211ae79340cac7df62044).
5. Сравнить [повторный запуск с сохранённым адаптером](https://github.com/VKlin357/DecisionTrace/commit/bfc155f3f2192fbcb38621a4b4c1ce74cb0e577a) с [контрольным запуском на той же видеокарте](https://github.com/VKlin357/DecisionTrace/commit/b4c4d015be08b1a58457bb3538fd0d633824528b). Записать версию Python, команды, результат и любые расхождения с инструкцией.

## [ne-olya](https://github.com/ne-olya) · Диалоги и разметка

**От диалога до эталона.** В `generate.py` и `study/routing.py` задаются два разных эксперимента. В первом меняется ответ участника, во втором меняется только адресат ответа. В `study/corpus.py` и `extension/data.py` загружаются внешние корпуса. Проверить разбиение выборок и восстановить эталоны по тексту помогают тесты данных, графа и разметки.

**Как по переписке отличить отмену договорённости от ситуации, когда решения ещё нет?**

Для самостоятельной разметки сначала заполнить отдельную копию [пустой формы](DecisionTrace-32.xlsx). До отправки формы не открывать ключ, разборы и прогнозы.

1. После сдачи формы сопоставить [отдельные сценарии](https://github.com/VKlin357/DecisionTrace/commit/eecfa2ae8a6e174e3ff142fcbda8ce6c994ab530), [шаблонные диалоги](https://github.com/VKlin357/DecisionTrace/commit/e48a163a7deedd1957c36d200ae9b08f17324986) и [пары с одинаковым текстом](https://github.com/VKlin357/DecisionTrace/commit/0a97c5211c9af637084c30a6e6efe0735fb3435c). Выбрать пример, где ответ зависит только от ссылки на реплику.
2. Разобрать, как [тесты выявляют пропущенные варианты ответа](https://github.com/VKlin357/DecisionTrace/commit/129c47d29bb91f934f506cbe672147cc31e7ad71) и как [в протоколе разделены выборки](https://github.com/VKlin357/DecisionTrace/commit/4b8ab2a51e204ec7e8a032b77d3ffd9c67193a45).
3. Сверить [инструкцию](https://github.com/VKlin357/DecisionTrace/commit/e78ccadcebbb296dcec9b0f963629469bc6ad0cc) с [форматом Excel](https://github.com/VKlin357/DecisionTrace/commit/2205f40bd741e38c1c677059ed13981644327367). Объяснить, почему [сравнение двух разметок](https://github.com/VKlin357/DecisionTrace/commit/2949ef37c187c925bb837ce4a3896ce391397e27) и сверка одной таблицы с ключом отвечают на разные вопросы.

## [ez3nx](https://github.com/ez3nx) · RuBERT и графовые модели

**Когда для классификации двух реплик полезно знать об их соседях?**

В `encoder.py` RuBERT распознаёт тип русской реплики. В `study/network.py` модель объединяет информацию о соседних связях. В `extension/plan.py` зафиксирован план обучения. Разобрать разницу между моделью на одной паре и моделью с графом, затем сравнить результаты на STAC, MSDC и SciDTB.

1. По [инструкции запуска](REPRODUCE.md) повторить расчёты на сохранённых результатах. Сверить [граф связей](https://github.com/VKlin357/DecisionTrace/commit/c664f3c8650ef3e7902ad3b85fb5b5368c826135), [правила оценки](https://github.com/VKlin357/DecisionTrace/commit/6d1051bb90189b21e50b66e60f007deedaf6be0a) и [число правильных ответов STAC](https://github.com/VKlin357/DecisionTrace/commit/5636feb8acc8b5dd3e48605b4b90c8b91d86e2ef).
2. Найти в `tests/test_graph.py` проверку, что эталонные метки не попадают в признаки модели.
3. Выбрать по одному примеру, где учёт соседей исправляет ошибку и где создаёт новую. Объяснить, почему выигрыш на STAC нельзя автоматически переносить на все корпуса.

## [boboxa2010](https://github.com/boboxa2010) · Сравнение моделей и разбор ошибок

**От прогноза до цифры в отчёте.** В `audit.py` сравниваются разметка и ключ. В `study/crosscheck.py` и `extension/evaluate.py` оценки пересчитываются из сохранённых прогнозов. В `study/verify.py` результат STAC сопоставляется с официальной метрикой. В `tests/test_paper.py` числа из отчёта сверяются с сохранёнными прогнозами.

**Почему модель выбрала пятницу, хотя участники чата ещё не договорились?**

Первая разметка 32 диалогов готова. [При сверке](https://github.com/VKlin357/DecisionTrace/commit/d10bf9dcf21af760349deaa111e6d82a69df15fa) все ответы и номера реплик совпали с ключом.

1. Запустить `python3 audit.py --scores`. Сверить [подсчёт правильных ответов и пар](https://github.com/VKlin357/DecisionTrace/commit/2b6bb905e4ac890a78ea1c4883f3bd0f53039a92) с [проверкой сохранённых прогнозов](https://github.com/VKlin357/DecisionTrace/commit/702d76da5829bcc1a649542e2a1c9c53da23cacc).
2. Сравнить два эксперимента. В одном мы [меняем порядок вариантов ответа](https://github.com/VKlin357/DecisionTrace/commit/4dfbc38c257fe6eff142f11afb9c706968e0507a), в другом [меняем ссылку в самом диалоге](https://github.com/VKlin357/DecisionTrace/commit/21b55573a4894786f9ec97a2b1cc2279ba2098f4). Выбрать пример, на котором разница понятна без формул.
3. Подготовить ответ о том, как [совпадения между выборками](https://github.com/VKlin357/DecisionTrace/commit/a8ea343950d7763ea9943af93f579821a7b8f856) влияют на выводы. Сопоставить [повторный расчёт метрик](https://github.com/VKlin357/DecisionTrace/commit/56cc9053c15747d53a13a3296b59f3db253651d2) с [ограничениями сравнения](https://github.com/VKlin357/DecisionTrace/commit/39d3d2bc3648356626a1b53ff3119f976fc42249).
