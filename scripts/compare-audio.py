#!/usr/bin/env python3
"""Generate and transcribe a blind listening set through the local llama-swap API."""
import argparse
import html
import json
from pathlib import Path
import random
import subprocess
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
API = 'http://127.0.0.1:8080/v1/audio'
VOICES = ROOT / 'data/audio/voices'
OUT = ROOT / 'outputs/audio/listening'
LINES = {
    'Conversation': 'Wait, did you leave the window open? I can hear the sea from here.',
    'Narration': 'By noon the rain had stopped. A silver thread of sunlight slipped through the trees.',
    'Fear': 'Stay close. I thought I heard someone on the stairs.',
    'Whisper': 'The key is still in the lock. We can get out without waking anyone.',
    'Shout': 'Look out! Get away from the edge!',
    'Hesitation': 'Well, I... I suppose that was the plan. What could possibly go wrong?',
    'Pronunciation': 'On Thursday, Siobhan took the train from Edinburgh to Worcester.',
    'Continuity': 'The harbor is different now. Only the gulls remember us.\n\nYears later, I still take the long way home across that bridge.',
}
DIRECTION = {'Fear': 'terrified', 'Whisper': 'whispering', 'Shout': 'shouting', 'Hesitation': 'chuckling, hesitant'}


def speak(payload, path):
    start = time.monotonic()
    result = subprocess.run(['curl', '-sS', '--fail-with-body', '--max-time', '420', '-o', str(path),
                             '-w', '%{time_starttransfer}', '-H', 'Content-Type: application/json',
                             '--data-binary', '@-', API + '/speech'], input=json.dumps(payload),
                            capture_output=True, text=True)
    elapsed = time.monotonic() - start
    if result.returncode:
        error = path.read_bytes()[:800] if path.exists() else b''
        raise RuntimeError(f'{payload["model"]}: {result.stderr} {error!r}')
    with wave.open(str(path)) as clip:
        duration = clip.getnframes() / clip.getframerate()
        if duration < 0.3 or not any(clip.readframes(clip.getnframes())):
            raise ValueError(f'Empty audio from {payload["model"]}')
    return dict(seconds=round(elapsed, 2), first_byte=round(float(result.stdout), 2), duration=round(duration, 2))


def transcribe(path, model):
    result = subprocess.check_output(['curl', '-fsS', '--max-time', '240', API + '/transcriptions',
                                      '-F', 'model=' + model, '-F', 'file=@' + str(path)])
    text = json.loads(result)['text'].strip()
    if not text:
        raise ValueError(f'Empty transcript from {model}')
    return text


def gallery(rows):
    order = random.sample(['breeze-tts', 'index-tts', 'fish-s2'], 3)
    page = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Harbor | Listening room</title>
<style>
:root{color:#172e32;background:#f6f1e5;font:17px/1.5 Georgia,serif}body{margin:auto;max-width:1120px;padding:4vw}
h1{font-size:clamp(2rem,6vw,4.2rem);font-weight:400;line-height:1;margin:24px 0}header{border-top:5px solid;padding:1.2em 0}
small,button,b{font:600 .85rem/1.5 monospace;letter-spacing:.04em}button{background:#0b5253;border:0;color:white;cursor:pointer;padding:12px 18px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,290px),1fr));gap:16px;margin-bottom:38px}
article{border-top:2px solid #c06842;padding:14px;background:#fffcf4;min-width:0}audio{display:block;width:100%;margin:12px 0}header audio{max-width:520px}
h2{font-weight:400;margin:0}p{margin-top:5px}body:not(.show) .reveal{display:none}summary{cursor:pointer}details{font-size:.92em}</style>
<header><small>HARBOR / LOCAL VOICE STUDY</small><h1>Listening room</h1>
<p>Compare each take with the synthetic narrator. Letters stay consistent across scenes. Timings include any model switch.</p>
<audio controls preload="none" src="reference.wav"></audio>
<button onclick="this.textContent=document.body.classList.toggle('show')?'Hide models':'Reveal models'">Reveal models</button></header>''']
    for case in dict.fromkeys(row['case'] for row in rows):
        page.append(f'<h2>{case}</h2><p>{html.escape(LINES[case])}</p><section>')
        for row in sorted((r for r in rows if r['case'] == case), key=lambda r: order.index(r['model'])):
            model = row['model']
            tag = 'ABC'[order.index(model)]
            page.append(f'''<article><b>TAKE {tag}</b> <b class="reveal">{model}</b>
<audio controls preload="none" src="{row['file']}"></audio>
<div class="reveal">{row['duration']} s audio / {row['seconds']} s generation / {row['first_byte']} s to first HTTP byte
<details><summary>Transcripts</summary>''')
            for name, text in row['transcripts'].items():
                page.append(f'<p><b>{name}</b><br>{html.escape(text)}</p>')
            page.append('</details></div></article>')
        page.append('</section>')
    page.append('''<script>document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true)</script></html>''')
    (OUT / 'index.html').write_text('\n'.join(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Only run the short emotional scene')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reference = VOICES / 'narrator.wav'
    if not reference.exists():
        transcript = next(s.split('|', 1)[1] for s in (VOICES / 'prompt_text').read_text().splitlines() if s.startswith('narrator|'))
        tmp = OUT / 'reference.wav'
        speak(dict(model='breeze-tts', input=transcript, response_format='wav', seed=273,
                   instruct='A warm adult storyteller with a clear, measured English speaking voice.'), tmp)
        with reference.open('xb') as dest:
            dest.write(tmp.read_bytes())
    (OUT / 'reference.wav').write_bytes(reference.read_bytes())
    rows = []
    for model in ('breeze-tts', 'index-tts', 'fish-s2'):
        for case, text in LINES.items():
            if args.quick and case != 'Fear':
                continue
            payload = dict(model=model, input=text, voice='narrator', response_format='wav', seed=421)
            emotion = DIRECTION.get(case)
            if emotion:
                if model == 'fish-s2':
                    payload['input'] = f'[{emotion}] {text}'
                elif model == 'index-tts':
                    payload['options'] = dict(emotion_text=emotion, use_emotion_text=True, emotion_alpha=0.7)
                else:
                    payload['instruct'] = f'Speak in a {emotion} voice.'
            path = OUT / f'{model}-{case.lower()}.wav'
            timing = speak(payload, path)
            transcripts = {m: transcribe(path, m) for m in ['whisper-turbo', 'parakeet']}
            rows.append(dict(case=case, model=model, file=path.name, transcripts=transcripts, payload=payload, **timing))
            print(model, case, timing, transcripts, flush=True)
    (OUT / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
    gallery(rows)


if __name__ == '__main__':
    main()
