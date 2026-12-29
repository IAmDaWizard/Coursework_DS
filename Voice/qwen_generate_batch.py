import argparse, csv, hashlib, json, random
from itertools import combinations
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio
from qwen_tts import Qwen3TTSModel

MODEL = 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
SR = 48000
N_FFT = 2048
HOP = 512
MELS = 128
XFADE = 0.35
E = {'01_neutral': 'Speak neutrally and evenly.', '02_calm': 'Speak calmly and softly.',
     '03_happy': 'Speak with clear happiness and energetic intonation.', '04_sad': 'Speak sadly, slowly and quietly.',
     '05_angry': 'Speak with controlled anger and tense intonation.',
     '06_fearful': 'Speak with fear and noticeable tension.', '07_disgust': 'Speak with clear disgust.',
     '08_surprised': 'Speak with strong surprise and expressive intonation.'}
TEXTS = ['Сегодня мы проверяем эмоциональную выразительность речи.', 'Это контрольная запись для исследования голоса.',
         'Мы создаём синтетические данные для курсового проекта.', 'Пожалуйста, внимательно прослушайте эту запись.']
LANG_TEXTS = {'Russian': 'Сегодня мы проверяем эмоциональную выразительность речи.',
              'English': 'Today we are testing emotional expressiveness in speech.',
              'German': 'Heute testen wir den emotionalen Ausdruck der Stimme.',
              'Spanish': 'Hoy probamos la expresividad emocional de la voz.',
              'French': "Aujourd'hui, nous testons l'expressivité émotionnelle de la voix.",
              'Italian': "Oggi testiamo l'espressività emotiva della voce."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--count', type=int, default=100)
    a = p.parse_args()
    out = Path('data/qwen_synthetic')
    aud = out / 'audio'
    spec = out / 'spectrograms'
    aud.mkdir(parents=True, exist_ok=True)
    spec.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(MODEL, device_map='cpu', dtype=torch.float32)
    speaker = model.get_supported_speakers()[0]
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
                                               n_mels=MELS, f_min=20, f_max=24000, power=2.0)
    labels = out / 'labels.csv'
    rows = []
    if labels.exists(): rows = list(csv.DictReader(labels.open(encoding='utf-8')))
    codes = list(E)
    excluded = {frozenset(('01_neutral', '02_calm')), frozenset(('03_happy', '04_sad')),
                frozenset(('05_angry', '06_fearful')), frozenset(('07_disgust', '08_surprised'))}
    pairs = [pair for pair in combinations(codes, 2) if frozenset(pair) not in excluded]
    emotion_counts = {c: 0 for c in codes}
    rng = random.Random(20261214 + a.start)
    for j in range(a.start, a.start + a.count):
        available = [pair for pair in pairs if
                     emotion_counts[pair[0]] < (2 * a.count + 7) // 8 or emotion_counts[pair[1]] < (
                             2 * a.count + 7) // 8]
        c1, c2 = min(available, key=lambda pair: (emotion_counts[pair[0]] + emotion_counts[pair[1]], rng.random()))
        emotion_counts[c1] += 1
        emotion_counts[c2] += 1
        language, text = rng.choice(list(LANG_TEXTS.items()))
        parts = []
        for c in (c1, c2):
            w, sr = model.generate_custom_voice(text=text, speaker=speaker, language=language, instruct=E[c])
            x = np.asarray(w[0], dtype=np.float32)
            x = torch.from_numpy(x).unsqueeze(0)
            x = torchaudio.functional.resample(x, sr, SR).squeeze().numpy() if sr != SR else x.squeeze().numpy()
            parts.append(x)
        n = min(int(XFADE * SR), len(parts[0]), len(parts[1]))
        x = np.concatenate(
            [parts[0][:-n], parts[0][-n:] * np.linspace(1, 0, n) + parts[1][:n] * np.linspace(0, 1, n), parts[1][n:]])
        x = x / max(1, float(np.max(np.abs(x))))
        name = f'qwen_{j + 1:04d}_{c1[:2]}_{c2[:2]}.wav'
        path = aud / name
        sf.write(path, x, SR, subtype='PCM_16')
        z = torch.log(mel(torch.from_numpy(x).float().unsqueeze(0)).clamp_min(1e-10)).squeeze().numpy().astype(
            'float32')
        sn = path.stem + '.npy'
        np.save(spec / sn, z)
        rows.append(
            {'file_name': f'audio/{name}', 'emotion_codes': f'{c1[:2]}|{c2[:2]}', 'emotions': f'{c1[3:]}|{c2[3:]}',
             'language': language, 'spectrogram_file': f'spectrograms/{sn}', 'text': text, 'model': MODEL,
             'speaker': speaker, 'crossfade_seconds': XFADE, 'sample_rate': SR,
             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        print(f'{j + 1}: {name}', flush=True)
    with labels.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]));
        w.writeheader();
        w.writerows(rows)
    print(f'Completed batch: {a.start}-{a.start + a.count - 1}')


if __name__ == '__main__':
    main()
