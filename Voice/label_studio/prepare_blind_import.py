from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "enriched" / "audio"
BLIND_DIR = PROJECT_ROOT / "label_studio" / "audio_blind"
MAPPING_PATH = PROJECT_ROOT / "label_studio" / "blind_file_mapping.csv"
TASKS_PATH = PROJECT_ROOT / "label_studio" / "tasks_200_blind.json"

EMOTION_TO_CODE = {
    "neutral": "01",
    "calm": "02",
    "happy": "03",
    "sad": "04",
    "angry": "05",
    "fearful": "06",
    "disgust": "07",
    "surprised": "08",
}

NAME_PATTERN = re.compile(
    r"^external_multilabel_(?P<number>\d{4})_"
    r"(?P<emotion_1>[a-z]+)__(?P<emotion_2>[a-z]+)\.wav$"
)


def main() -> None:
    sources = sorted(SOURCE_DIR.glob("*.wav"))
    if len(sources) != 200:
        raise RuntimeError(f"Expected 200 WAV files, found {len(sources)}")

    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    tasks: list[dict[str, dict[str, str]]] = []

    for index, source in enumerate(sources, start=1):
        match = NAME_PATTERN.match(source.name)
        if match is None:
            raise RuntimeError(f"Unexpected source filename: {source.name}")

        emotion_1 = match.group("emotion_1")
        emotion_2 = match.group("emotion_2")
        if emotion_1 not in EMOTION_TO_CODE or emotion_2 not in EMOTION_TO_CODE:
            raise RuntimeError(f"Unknown emotion in filename: {source.name}")

        blind_name = f"voice_enriched_{index:04d}.wav"
        destination = BLIND_DIR / blind_name
        shutil.copy2(source, destination)

        rows.append(
            {
                "blind_file_name": blind_name,
                "original_file_name": source.name,
                "emotion_1": emotion_1,
                "emotion_2": emotion_2,
                "emotion_code_1": EMOTION_TO_CODE[emotion_1],
                "emotion_code_2": EMOTION_TO_CODE[emotion_2],
            }
        )
        tasks.append(
            {
                "data": {
                    "audio": f"/data/local-files/?d=audio_blind/{blind_name}",
                    "file_name": blind_name,
                }
            }
        )

    with MAPPING_PATH.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with TASKS_PATH.open("w", encoding="utf-8") as stream:
        json.dump(tasks, stream, ensure_ascii=False, indent=2)

    print(f"Blind WAV files: {len(list(BLIND_DIR.glob('*.wav')))}")
    print(f"Mapping: {MAPPING_PATH}")
    print(f"Tasks: {TASKS_PATH}")


if __name__ == "__main__":
    main()
