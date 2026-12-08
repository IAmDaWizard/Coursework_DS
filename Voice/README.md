# Голосовой датасет для coursework

## Состав

- `original/Audio_Speech_Actors_01-24.zip` — официальный архив RAVDESS Speech.
- `original/Audio_Song_Actors_01-24.zip` — официальный архив RAVDESS Song.
- Одноимённые каталоги в `original/` — распакованные WAV-файлы: 1440 Speech и 1012 Song.
- `enriched/external_sources/audio/` — 200 новых многометочных WAV-файлов.
- `enriched/external_sources/RAVDESS_external_multilabel_enriched.zip` — архив новых WAV и их метаданных.
- `enriched/external_sources/external_enrichment_manifest.csv` — только 200 новых экземпляров.
- `enriched/external_sources/external_enrichment_instances.xlsx` — та же разметка в Excel и сводка классов.
- `enriched/external_sources/class_summary.csv` — контроль баланса классов.
- `enriched/external_sources/validation_report.json` — результаты автоматической проверки.
- `labels.csv` — единая разметка 2452 оригинальных и 200 новых файлов; имя каждого экземпляра находится в поле `file_name`, путь — в `relative_path`.

## Структура RAVDESS

Пример имени: `03-01-05-02-02-01-12.wav`.

Поля: `модальность-канал-эмоция-интенсивность-фраза-повтор-актёр`.

Классы эмоций:

- `01` neutral
- `02` calm
- `03` happy
- `04` sad
- `05` angry
- `06` fearful
- `07` disgust
- `08` surprised

## Внешнее обогащение

Обогащение не использует WAV из RAVDESS. Семь классов взяты из независимого
AlbEmo v1.0. Для класса `calm` использованы записи `boredom` из Berlin EmoDB 2.0
как явно обозначенный прокси. Это смысловое приближение, а не полное равенство
меток; оно записано в строках манифеста.

Каждый новый WAV склеен из двух разных внешних файлов разных классов с линейным
перекрытием 0,350 секунды. Использовано 400 уникальных исходников без повторов.
На каждый из восьми целевых классов приходится ровно 50 меток. Формат результата:
48 кГц, mono, PCM 16-bit.

Источники:

- RAVDESS: https://zenodo.org/records/1188976
- AlbEmo v1.0: https://zenodo.org/records/21638085
- Berlin EmoDB 2.0: https://zenodo.org/records/17651657
