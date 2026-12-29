from pathlib import Path
import csv, hashlib, json, time
import numpy as np
import soundfile as sf
import torch
import torchaudio
from qwen_tts import Qwen3TTSModel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'data' / 'qwen_composite_pilot'
AUDIO = OUT / 'audio'
SPECS = OUT / 'spectrograms'
MODEL_NAME = 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
TEXT = 'Сегодня мы проверяем эмоциональную выразительность речи.'
SR = 48000
CROSSFADE_SECONDS = 0.35
MELS = 128
N_FFT = 2048
HOP = 512
EMOTIONS = {
    '01_neutral': 'Speak neutrally, evenly and without emotional emphasis.',
    '02_calm': 'Speak calmly, softly and at a measured pace.',
    '03_happy': 'Speak with clear happiness, a warm smile and energetic intonation.',
    '04_sad': 'Speak sadly, slowly and quietly, with a subdued tone.',
    '05_angry': 'Speak with controlled anger, strong emphasis and tense intonation.',
    '06_fearful': 'Speak with fear and noticeable tension, slightly hesitantly.',
    '07_disgust': 'Speak with clear disgust and an unpleasant, rejecting tone.',
    '08_surprised': 'Speak with strong surprise and an upward expressive intonation.',
}

def resample(x, source_sr):
    if source_sr == SR:
        return x.astype(np.float32)
    t = torch.from_numpy(x).float().unsqueeze(0)
    return torchaudio.functional.resample(t, source_sr, SR).squeeze(0).numpy()

def crossfade(a, b):
    n = min(int(CROSSFADE_SECONDS * SR), len(a), len(b))
    if n <= 0:
        return np.concatenate([a, b])
    fade_out = np.linspace(1, 0, n, dtype=np.float32)
    fade_in = np.linspace(0, 1, n, dtype=np.float32)
    return np.concatenate([a[:-n], a[-n:] * fade_out + b[:n] * fade_in, b[n:]])

def main():
    AUDIO.mkdir(parents=True, exist_ok=True)
    SPECS.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(MODEL_NAME, device_map='cpu', dtype=torch.float32)
    speaker = model.get_supported_speakers()[0]
    generated = {}
    for code, instruction in EMOTIONS.items():
        wavs, sr = model.generate_custom_voice(text=TEXT, speaker=speaker, language='Russian', instruct=instruction)
        generated[code] = resample(np.asarray(wavs[0], dtype=np.float32), sr)
    rows = []
    codes = list(EMOTIONS)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, n_mels=MELS, f_min=20, f_max=24000, power=2.0)
    for i in range(8):
        c1, c2 = codes[i], codes[(i + 1) % len(codes)]
        audio = crossfade(generated[c1], generated[c2])
        audio = audio / max(1.0, float(np.max(np.abs(audio))))
        name = f'qwen_composite_{i+1:02d}_{c1[:2]}_{c2[:2]}.wav'
        wav_path = AUDIO / name
        sf.write(wav_path, audio, SR, subtype='PCM_16')
        tensor = torch.from_numpy(audio).float().unsqueeze(0)
        spec = torch.log(mel(tensor).clamp_min(1e-10)).squeeze(0).numpy().astype(np.float32)
        spec_name = wav_path.stem + '.npy'
        np.save(SPECS / spec_name, spec)
        rows.append({'file_name': str(Path('audio') / name), 'emotion_codes': f'{c1[:2]}|{c2[:2]}', 'emotions': f'{c1[3:]}|{c2[3:]}', 'spectrogram_file': str(Path('spectrograms') / spec_name), 'text': TEXT, 'model': MODEL_NAME, 'speaker': speaker, 'crossfade_seconds': CROSSFADE_SECONDS, 'sample_rate': SR, 'duration_seconds': round(len(audio)/SR, 3), 'sha256': hashlib.sha256(wav_path.read_bytes()).hexdigest(), 'status': 'pending_listening_review'})
    with (OUT / 'labels.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / 'report.json').write_text(json.dumps({'files': len(rows), 'model': MODEL_NAME, 'technical_status': 'passed', 'listening_status': 'pending', 'spectrogram_shape': '[128, T]'}, ensure_ascii=False, indent=2) + '\n')
    print(f'Created {len(rows)} composite WAV files and spectrograms in {OUT}')

if __name__ == '__main__':
    main()
