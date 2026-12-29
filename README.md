# Курсовой проект: влияние обогащения данных на обучение моделей

Сравнение исходных данных, ручного обогащения, синтетики и их сочетания по качеству, устойчивости и затратам. Два направления: классификация фишинговых сайтов (CatBoost) и многометочная классификация эмоций в аудио (CNN).

## Быстрый обзор

| Этап | Табличные данные | Аудио |
|---|---|---|
| EDA до и после | [Исходный](Phishing_Enrichment/Phishing_Websites_EDA.ipynb), [после](Phishing_Enrichment/Phishing_Websites_EDA_After_Enrichment.ipynb) | [Исходный](Voice/RAVDESS_EDA_Original.ipynb), [после](Voice/RAVDESS_EDA_After_Enrichment.ipynb) |
| Подготовка и обучение | [Скрипты](Phishing_Enrichment/scripts/), [протокол](Phishing_Enrichment/README_training_v2.md) | [Скрипты](Voice/scripts/), [разметка](Voice/label_studio/README.md) |
| Валидация | [Метрики CV](Phishing_Enrichment/data/catboost_seed44_v1/validation_summary.csv), [тест](Phishing_Enrichment/data/catboost_seed44_v1/test_summary.csv) | [Метрики CV](Voice/data/cnn_cv_selected34_v1/fold_metrics.csv), [тест](Voice/data/cnn_cv_selected34_v1/final_test/summary.csv) |
| Устойчивость и затраты | [Шум и кривые](Phishing_Enrichment/data/catboost_seed44_v1/) | [Шум и кривые](Voice/data/cnn_cv_selected34_v1/) |

Итоговые таблицы и выводы: [сравнение](final_comparison_slide14/report.md), [CSV](final_comparison_slide14/comparison.csv).

## Данные и постановка

- **Сайты:** [UCI Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing%20websites), 11 055 строк. Добавлено 100 объектов: 50 фишинговых из PhishTank и 50 кандидатов легитимного класса из Tranco. Источники и ограничения описаны в [README направления](Phishing_Enrichment/README.md).
- **Аудио:** [RAVDESS](https://zenodo.org/records/1188976), 2 452 записи с одной меткой. Из [AlbEmo](https://zenodo.org/records/21638085) и [Berlin EmoDB](https://zenodo.org/records/17651657) подготовлено 200 составных записей с двумя эмоциями. Для calm использован приближённый прокси boredom. Дополнительно сгенерировано 3 000 записей Qwen3-TTS.
- **Синтетика таблиц:** TVAE; сравниваются добавления 100 и 11 055 строк. Для аудио сравниваются 200 и 3 000 синтетических записей.
- **Разметка:** [Codebook](docs/Codebook.docx), [попарное согласие и κ](Voice/data/annotation_agreement/consensus_results/summary.json), [конфигурация Label Studio](Voice/label_studio/label_config.xml).

## Эксперименты

Для каждой задачи шесть вариантов: исходный, с ручным обогащением, с малой синтетикой, с ручным и малой синтетикой, с полной синтетикой, с ручным и полной синтетикой. Варианты сравниваются на одинаковых пяти фолдах; параметры и seed зафиксированы внутри каждой задачи.

- **CatBoost:** [обучение](Phishing_Enrichment/scripts/train_tabular_seed44.py), seed 44, 486 деревьев. Метрики F1, ROC AUC, log loss и другие; время и пик RSS отдельного процесса. Ручные строки — приближённая реконструкция, не полные исходные наблюдения. Подробности и ограничения выбора донора — в [протоколе](Phishing_Enrichment/data/enrichment_train_only_v2/protocol.json).
- **CNN:** [обучение](Voice/scripts/cnn_cv_selected34.py), seed 42, обучение с нуля на Log-Mel. Метрики macro/micro F1, AUC, BCE, Hamming loss; шум добавляется к спектрограммам. [Конфигурация](Voice/data/cnn_cv_selected34_v1/config.json) и [парный bootstrap](Voice/data/cnn_cv_selected34_v1/final_test/paired_bootstrap.json) сохранены. Тест RAVDESS одноярлыковый и не доказывает качество распознавания двух эмоций.

Разброс по фолдам описательный: фолды зависимы. Метки Qwen заданы промптами, а не независимыми экспертами. Дополнительная многометочная проверка ограничена пересечением дикторов и предшествующим использованием данных.

## Данные и окружение

Код, таблицы, планы и метрики находятся в Git. WAV, NPY, веса моделей и база Label Studio не включены. Материалы проекта: [Google Drive](https://drive.google.com/drive/folders/1JOyd9zUkhbZLx0jNxigrjXPjIiCPCE3L?hl=ru). Для воспроизведения нужны исходные корпуса и архивы данных; соблюдайте лицензии. Распакуйте их так, чтобы файлы находились в Voice/data/ и Phishing_Enrichment/data/ согласно путям в конфигурациях.

Версии библиотек: [окружения](reproducibility/environments/). Используются Python, Jupyter, NumPy, pandas, scikit-learn, CatBoost, PyTorch, torchaudio, TVAE и Label Studio.

Пример отдельного окружения для табличной модели:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r reproducibility/environments/requirements-catboost.txt scikit-learn
~~~

EDA можно открыть в Jupyter после установки jupyter, pandas, numpy и matplotlib. Для CNN используйте отдельное окружение с PyTorch, NumPy и scikit-learn; версии исходного запуска записаны в конфигурации.

## Повторный запуск

Из корня репозитория, после восстановления данных:

~~~bash
python Phishing_Enrichment/scripts/train_tabular_seed44.py
python Voice/scripts/cnn_cv_selected34.py
~~~

Скрипты запускают обучение, а не только чтение метрик. CatBoost отказывается перезаписывать существующий каталог результатов; CNN проверяет конфигурацию и пропускает готовые запуски. Для нового полного прогона используйте отдельную копию проекта без каталогов результатов. Некоторые аудиоскрипты содержат абсолютный путь к исходной рабочей папке: на другом компьютере потребуется настроить путь к данным. Изменение скрипта меняет его хеш, поэтому старые результаты нельзя считать идентичными новому запуску.

## Документы

- [Codebook](docs/Codebook.docx), [журнал работ](docs/Журнал%20учета%20работ.docx).
- [Чек-лист сдачи](SUBMISSION_CHECKLIST.md). Отчёт и архивы датасетов подаются отдельно; исходный LaTeX в docs/main.tex является черновиком.
