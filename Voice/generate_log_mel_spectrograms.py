#!/usr/bin/env python3
"""Generate one Log-Mel .npy file for every audio row in labels.csv.

The script does not modify source WAV files. It loads each recording into memory,
converts multichannel audio to mono, resamples only when necessary, builds a
variable-length Log-Mel spectrogram and writes its filename to labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio


TARGET_SAMPLE_RATE = 48_000
N_FFT = 2_048
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 20.0
F_MAX = 24_000.0
POWER = 2.0
LOG_EPSILON = 1e-6
SPECTROGRAM_COLUMN = "spectrogram_file_name"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate variable-length Log-Mel .npy files and add their names "
            "to data/labels.csv."
        )
    )
    parser.add_argument(
        "--voice-root",
        type=Path,
        default=None,
        help=(
            "Path to the Voice project. If omitted, the script checks its own "
            "folder and the current working directory."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild existing .npy files instead of validating and reusing them.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate paths, labels and one audio transformation without writing files.",
    )
    return parser.parse_args()


def resolve_voice_root(explicit_root: Path | None) -> Path:
    candidates = []
    if explicit_root is not None:
        candidates.append(explicit_root.expanduser().resolve())
    candidates.extend([Path(__file__).resolve().parent, Path.cwd().resolve()])

    for candidate in candidates:
        if (candidate / "data" / "labels.csv").is_file():
            return candidate

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        "Could not find data/labels.csv. Move this script to the Voice folder "
        "or pass --voice-root. Checked:\n" + checked
    )


def read_labels(labels_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with labels_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {labels_path}")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    required = {"file_name", "emotion_code"}
    missing_columns = required.difference(fieldnames)
    if missing_columns:
        raise ValueError(
            f"labels.csv is missing required columns: {sorted(missing_columns)}"
        )
    if not rows:
        raise ValueError("labels.csv contains no data rows")

    names = [row["file_name"].strip() for row in rows]
    blank_names = [index + 2 for index, name in enumerate(names) if not name]
    if blank_names:
        raise ValueError(f"Blank file_name values on CSV rows: {blank_names[:10]}")

    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        raise ValueError(f"Duplicate file_name values: {duplicate_names[:10]}")

    for row, name in zip(rows, names):
        row["file_name"] = name

    return rows, fieldnames


def build_audio_index(voice_root: Path) -> dict[str, Path]:
    search_roots = [
        voice_root / "data" / "original",
        voice_root / "data" / "enriched" / "audio",
    ]
    index: dict[str, Path] = {}

    for search_root in search_roots:
        if not search_root.is_dir():
            raise FileNotFoundError(f"Audio folder not found: {search_root}")
        for audio_path in sorted(search_root.rglob("*")):
            if not audio_path.is_file() or audio_path.suffix.lower() != ".wav":
                continue
            if audio_path.name in index:
                raise ValueError(
                    "Two WAV files have the same filename:\n"
                    f"  - {index[audio_path.name]}\n"
                    f"  - {audio_path}"
                )
            index[audio_path.name] = audio_path

    return index


def validate_correspondence(
    rows: list[dict[str, str]], audio_index: dict[str, Path]
) -> None:
    label_names = {row["file_name"] for row in rows}
    audio_names = set(audio_index)
    missing_audio = sorted(label_names - audio_names)
    unlabeled_audio = sorted(audio_names - label_names)

    if missing_audio:
        raise FileNotFoundError(
            f"{len(missing_audio)} labels have no WAV file. Examples: "
            f"{missing_audio[:10]}"
        )
    if unlabeled_audio:
        raise ValueError(
            f"{len(unlabeled_audio)} WAV files are absent from labels.csv. Examples: "
            f"{unlabeled_audio[:10]}"
        )


def make_output_names(rows: list[dict[str, str]]) -> dict[str, str]:
    output_names = {
        row["file_name"]: f"{Path(row['file_name']).stem}.npy" for row in rows
    }
    names = list(output_names.values())
    duplicate_outputs = sorted({name for name in names if names.count(name) > 1})
    if duplicate_outputs:
        raise ValueError(
            "Different WAV files would produce identical .npy names: "
            f"{duplicate_outputs[:10]}"
        )
    return output_names


def load_and_prepare_audio(audio_path: Path) -> tuple[torch.Tensor, int, int]:
    # All project WAV files were validated as uncompressed PCM 16-bit during EDA.
    # Reading them with Python's standard library avoids an unnecessary FFmpeg
    # dependency. The resulting tensor has shape [channels, samples].
    with wave.open(str(audio_path), "rb") as wav_file:
        original_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        frame_count = wav_file.getnframes()
        compression = wav_file.getcomptype()
        raw_pcm = wav_file.readframes(frame_count)

    if compression != "NONE":
        raise ValueError(f"Compressed WAV is not supported: {audio_path}")
    if sample_width != 2:
        raise ValueError(
            f"Expected PCM 16-bit WAV, got {sample_width * 8}-bit: {audio_path}"
        )
    if original_channels < 1 or frame_count < 1:
        raise ValueError(f"Empty or invalid WAV: {audio_path}")

    pcm = np.frombuffer(raw_pcm, dtype="<i2")
    expected_values = frame_count * original_channels
    if pcm.size != expected_values:
        raise ValueError(
            f"PCM size mismatch for {audio_path}: {pcm.size} != {expected_values}"
        )

    pcm = pcm.reshape(frame_count, original_channels)
    waveform = torch.from_numpy(pcm.astype(np.float32) / 32768.0).transpose(0, 1)

    if not torch.isfinite(waveform).all():
        raise ValueError(f"Audio contains NaN or infinity: {audio_path}")
    if waveform.abs().max().item() > 1.0001:
        raise ValueError(
            f"Audio is outside normalized PCM range [-1, 1]: {audio_path}"
        )

    if original_channels > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )
        sample_rate = TARGET_SAMPLE_RATE

    return waveform, sample_rate, original_channels


def build_log_mel_transform() -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=N_FFT,
        hop_length=HOP_LENGTH,
        f_min=F_MIN,
        f_max=F_MAX,
        n_mels=N_MELS,
        power=POWER,
        center=True,
        pad_mode="reflect",
        norm=None,
        mel_scale="htk",
    )


def create_log_mel(
    audio_path: Path,
    mel_transform: torchaudio.transforms.MelSpectrogram,
) -> tuple[np.ndarray, int]:
    waveform, sample_rate, original_channels = load_and_prepare_audio(audio_path)
    if sample_rate != TARGET_SAMPLE_RATE:
        raise AssertionError("Internal sample-rate check failed")

    with torch.inference_mode():
        mel = mel_transform(waveform)
        log_mel = torch.log(mel.clamp_min(LOG_EPSILON)).squeeze(0)

    if log_mel.ndim != 2 or log_mel.shape[0] != N_MELS:
        raise ValueError(
            f"Unexpected Log-Mel shape for {audio_path}: {tuple(log_mel.shape)}"
        )
    if not torch.isfinite(log_mel).all():
        raise ValueError(f"Log-Mel contains NaN or infinity: {audio_path}")

    return log_mel.cpu().numpy().astype(np.float32, copy=False), original_channels


def atomic_save_npy(array: np.ndarray, output_path: Path) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}_", suffix=".npy", dir=output_path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as file:
            np.save(file, array, allow_pickle=False)
        os.replace(temporary_name, output_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def validate_existing_npy(path: Path) -> None:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32:
        raise ValueError(f"Existing spectrogram is not float32: {path}")
    if array.ndim != 2 or array.shape[0] != N_MELS or array.shape[1] == 0:
        raise ValueError(f"Existing spectrogram has invalid shape {array.shape}: {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"Existing spectrogram contains NaN or infinity: {path}")


def write_labels_atomically(
    labels_path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
) -> Path:
    if SPECTROGRAM_COLUMN not in fieldnames:
        fieldnames = [*fieldnames, SPECTROGRAM_COLUMN]

    backup_path = labels_path.with_name("labels_before_spectrograms.csv")
    if not backup_path.exists():
        shutil.copy2(labels_path, backup_path)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".labels_", suffix=".csv", dir=labels_path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, labels_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    return backup_path


def config_dict() -> dict[str, object]:
    return {
        "representation": "natural-log Mel power spectrogram",
        "sample_rate": TARGET_SAMPLE_RATE,
        "n_fft": N_FFT,
        "win_length": N_FFT,
        "hop_length": HOP_LENGTH,
        "n_mels": N_MELS,
        "f_min": F_MIN,
        "f_max": F_MAX,
        "power": POWER,
        "log_epsilon": LOG_EPSILON,
        "mel_scale": "htk",
        "mel_norm": None,
        "center": True,
        "pad_mode": "reflect",
        "dtype": "float32",
        "stored_padding": False,
        "standardized": False,
    }


def check_existing_config(config_path: Path, overwrite: bool) -> None:
    if not config_path.exists():
        return
    with config_path.open("r", encoding="utf-8") as file:
        existing = json.load(file)
    expected = config_dict()
    if existing != expected and not overwrite:
        raise ValueError(
            f"Existing configuration differs from this script: {config_path}. "
            "Use --overwrite only if all spectrograms should be rebuilt."
        )


def main() -> int:
    args = parse_args()
    voice_root = resolve_voice_root(args.voice_root)
    labels_path = voice_root / "data" / "labels.csv"
    output_dir = voice_root / "data" / "spectrograms"
    config_path = output_dir / "spectrogram_config.json"

    rows, fieldnames = read_labels(labels_path)
    audio_index = build_audio_index(voice_root)
    validate_correspondence(rows, audio_index)
    output_names = make_output_names(rows)
    mel_transform = build_log_mel_transform()

    print(f"Voice project: {voice_root}")
    print(f"Labels: {len(rows)}")
    print(f"Matched WAV files: {len(audio_index)}")
    print(f"Output folder: {output_dir}")

    sample_path = audio_index[rows[0]["file_name"]]
    sample_log_mel, sample_channels = create_log_mel(sample_path, mel_transform)
    print(
        f"Test transformation: {sample_path.name} -> {sample_log_mel.shape}, "
        f"source channels={sample_channels}"
    )

    if args.check_only:
        print("Check completed successfully. No files were written.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    check_existing_config(config_path, args.overwrite)

    created = 0
    reused = 0
    stereo_converted = 0
    shapes: list[tuple[int, int]] = []

    total = len(rows)
    for index, row in enumerate(rows, start=1):
        audio_name = row["file_name"]
        output_name = output_names[audio_name]
        output_path = output_dir / output_name

        if output_path.exists() and not args.overwrite:
            validate_existing_npy(output_path)
            array = np.load(output_path, mmap_mode="r", allow_pickle=False)
            shapes.append((int(array.shape[0]), int(array.shape[1])))
            reused += 1
        else:
            array, original_channels = create_log_mel(
                audio_index[audio_name], mel_transform
            )
            atomic_save_npy(array, output_path)
            shapes.append((int(array.shape[0]), int(array.shape[1])))
            created += 1
            if original_channels > 1:
                stereo_converted += 1

        row[SPECTROGRAM_COLUMN] = output_name

        if index == 1 or index % 50 == 0 or index == total:
            print(f"Processed {index}/{total}")

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config_dict(), file, ensure_ascii=False, indent=2)
        file.write("\n")

    backup_path = write_labels_atomically(labels_path, rows, fieldnames)

    lengths = [shape[1] for shape in shapes]
    print("\nCompleted successfully")
    print(f"Created .npy files: {created}")
    print(f"Reused valid .npy files: {reused}")
    print(f"Stereo files converted to mono during this run: {stereo_converted}")
    print(f"Spectrogram shape: [{N_MELS}, T]")
    print(f"Minimum T: {min(lengths)}; maximum T: {max(lengths)}")
    print(f"Updated labels: {labels_path}")
    print(f"Original labels backup: {backup_path}")
    print("Spectrograms remain variable-length; no padding or standardization was applied.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. labels.csv was not updated.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
