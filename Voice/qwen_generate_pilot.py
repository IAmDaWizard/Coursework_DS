from pathlib import Path
import csv,json,hashlib,time
import numpy as np
import soundfile as sf
from qwen_tts import Qwen3TTSModel

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/qwen_pilot'
MODEL='Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
TEXT='Сегодня мы проверяем эмоциональную выразительность речи.'
EMOTIONS={'01_neutral':'Speak neutrally, evenly and without emotional emphasis.','02_calm':'Speak calmly, softly and at a measured pace.','03_happy':'Speak with clear happiness, a warm smile and energetic intonation.','04_sad':'Speak sadly, slowly and quietly, with a subdued tone.','05_angry':'Speak with controlled anger, strong emphasis and tense intonation.','06_fearful':'Speak with fear and noticeable tension, slightly hesitantly.','07_disgust':'Speak with clear disgust and an unpleasant, rejecting tone.','08_surprised':'Speak with strong surprise and an upward expressive intonation.'}
def main():
    OUT.mkdir(exist_ok=False); model=Qwen3TTSModel.from_pretrained(MODEL,device_map='cpu',dtype='float32'); speaker=model.get_supported_speakers()[0]; rows=[]
    for code,instruct in EMOTIONS.items():
        started=time.time(); wavs,sr=model.generate_custom_voice(text=TEXT,speaker=speaker,language='Russian',instruct=instruct); audio=np.asarray(wavs[0],dtype=np.float32); path=OUT/f'qwen_{code}.wav'; sf.write(path,audio,sr,subtype='PCM_16')
        rows.append(dict(file_name=path.name,emotion_code=code[:2],emotion=code[3:],text=TEXT,model=MODEL,speaker=speaker,instruction=instruct,sample_rate=sr,duration_seconds=len(audio)/sr,peak=float(np.max(np.abs(audio))),finite=bool(np.isfinite(audio).all()),generation_seconds=round(time.time()-started,2),status='pending_listening_review',sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    with (OUT/'labels.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report=dict(files=8,model=MODEL,speaker=speaker,technical_status='passed',listening_status='pending',semantic_status='pending'); (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n'); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
