import argparse
import html
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


RATE = 16000
INPUTS = Path('/inputs')
OUTPUTS = Path('/outputs')
BASE_URL = 'http://127.0.0.1:18190/v1/audio'
ALIGNER = 'qwen3-align'
UNKNOWN = 'UNKNOWN'


def mounted_path(root, value):
    path = (root / value).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError(f'{value!r} must be inside {root}')
    return path


def transcribe(wav, model, language, script):
    route = 'alignments' if script else 'transcriptions/details'
    command = ['curl', '--silent', '--show-error', '--fail-with-body',
               '--form', f'file=@{wav};type=audio/wav',
               '--form-string', f'model={model}']
    if language:
        command.extend(['--form-string', f'language={language}'])
    if script:
        command.extend(['--form', f'text=<{script}'])
    result = subprocess.run([*command, f'{BASE_URL}/{route}'], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f'audio.cpp {route}: {result.stdout.strip() or result.stderr.strip()}')
    return json.loads(result.stdout)


def diarize(wav, speakers, threshold, threads):
    import numpy as np
    import sherpa_onnx

    segmentation = '/models/segmentation.onnx'
    embedding = '/models/embedding.onnx'
    if not all(Path(model).is_file() for model in (segmentation, embedding)):
        raise ValueError('missing speaker models; run docker compose run --rm audio-align-models')
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=threads),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=speakers or -1, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise ValueError('invalid Sherpa-ONNX diarization configuration')
    engine = sherpa_onnx.OfflineSpeakerDiarization(config)
    with wave.open(str(wav), 'rb') as audio:
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2').astype(np.float32)
    samples *= 1 / 32768
    labels = {}
    turns = []
    for turn in engine.process(samples).sort_by_start_time():
        label = labels.setdefault(turn.speaker, f'SPEAKER_{len(labels) + 1:02d}')
        turns.append({'start': max(0, turn.start), 'end': min(len(samples) / RATE, turn.end), 'speaker': label})
    return turns


def timed_words(response, duration):
    rate = response.get('sample_rate', RATE)
    words = []
    for word in response.get('words', []):
        start = word['start_sample'] / rate if 'start_sample' in word else word['start']
        end = word['end_sample'] / rate if 'end_sample' in word else word['end']
        text = word['word'].strip()
        if text:
            start = min(duration, max(0, start))
            words.append({**word, 'word': text, 'start': start, 'end': min(duration, max(start, end))})
    if not words and response.get('text', '').strip():
        raise ValueError('audio.cpp returned text but no word timestamps; enable model word timings')
    return sorted(words, key=lambda word: word['start'])


def assign_speakers(words, turns):
    next_turn = 0
    active = []
    for word in words:
        start, end = word['start'], word['end']
        while next_turn < len(turns) and turns[next_turn]['start'] <= end:
            active.append(turns[next_turn])
            next_turn += 1
        active = [turn for turn in active if turn['end'] > start]
        scores = {}
        for turn in active:
            overlap = min(turn['end'], end) - max(turn['start'], start)
            if overlap > 0 or start == end and turn['start'] <= start < turn['end']:
                scores[turn['speaker']] = scores.get(turn['speaker'], 0) + overlap
        word['speaker'] = max(scores, key=scores.get, default=UNKNOWN)


def join_words(words, language):
    result = []
    compact = language.lower() in {'zh', 'chinese', 'yue', 'cantonese', 'ja', 'japanese'}
    for word in words:
        text = word['word']
        if result and not compact and text[0] not in ',.!?;:%)]}' and result[-1][-1] not in '([{':
            result.append(' ')
        result.append(text)
    return ''.join(result)


def captions(words, language):
    group = []
    for word in words:
        if group and (word['speaker'] != group[-1]['speaker'] or len(group) >= 12
                      or word['start'] - group[-1]['end'] >= 0.8
                      or word['end'] - group[0]['start'] > 6):
            yield cue(group, language)
            group = []
        group.append(word)
    if group:
        yield cue(group, language)


def cue(words, language):
    start = round(words[0]['start'] * 1000)
    end = max(start + 1, round(max(word['end'] for word in words) * 1000))
    text = join_words(words, language)
    return start, end, f"{words[0]['speaker']}: {text}"


def timestamp(millis, separator):
    seconds, millis = divmod(millis, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}'


def save(destination, response, model, language, duration, words, turns):
    destination.mkdir(parents=True)
    payload = {
        'model': model, 'language': language, 'text': response.get('text', ''),
        'duration': duration, 'sample_rate': response.get('sample_rate', RATE),
        'words': words, 'speaker_turns': turns,
    }
    (destination / 'transcript.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with ((destination / 'transcript.txt').open('w', encoding='utf-8') as text,
          (destination / 'transcript.srt').open('w', encoding='utf-8') as srt,
          (destination / 'transcript.vtt').open('w', encoding='utf-8') as vtt):
        vtt.write('WEBVTT\n\n')
        for index, (start, end, label) in enumerate(captions(words, language), 1):
            text.write(label + '\n')
            escaped = html.escape(label, quote=False)
            srt.write(f"{index}\n{timestamp(start, ',')} --> {timestamp(end, ',')}\n{escaped}\n\n")
            vtt.write(f"{timestamp(start, '.')} --> {timestamp(end, '.')}\n{escaped}\n\n")


def main():
    parser = argparse.ArgumentParser(description='Transcribe or align local audio and label speakers.')
    parser.add_argument('audio', help='media file in /inputs')
    parser.add_argument('--script', help='UTF-8 verbatim transcript in /inputs; enables forced alignment')
    parser.add_argument('--output', help='new directory in /outputs (default: audio filename stem)')
    parser.add_argument('--model', choices=['parakeet', 'whisper-turbo'], help='ASR model (default: parakeet)')
    parser.add_argument('--language', help='language code, e.g. en; required for a non-English script')
    parser.add_argument('--speakers', type=int, help='known speaker count; default: estimate')
    parser.add_argument('--threshold', type=float, default=0.5, help='speaker clustering threshold (default: 0.5)')
    parser.add_argument('--threads', type=int, default=2, help='ONNX threads per model (default: 2)')
    options = parser.parse_args()
    if options.script and options.model:
        parser.error('--script uses the native forced aligner, not --model')
    if options.threads < 1 or (options.speakers is not None and options.speakers < 1):
        parser.error('--threads and --speakers must be positive')
    if not 0 < options.threshold < 1:
        parser.error('--threshold must be between 0 and 1')

    source = mounted_path(INPUTS, options.audio)
    destination = mounted_path(OUTPUTS, options.output or source.stem)
    if destination.exists():
        raise ValueError(f'output already exists: {destination}')
    model = ALIGNER if options.script else options.model or 'parakeet'
    language = options.language or ('en' if model in {ALIGNER, 'whisper-turbo'} else '')
    with tempfile.TemporaryDirectory() as working:
        wav = Path(working) / 'audio.wav'
        script = None
        if options.script:
            script = Path(working) / 'script.txt'
            transcript = mounted_path(INPUTS, options.script).read_text(encoding='utf-8-sig').strip()
            if not transcript:
                raise ValueError('the alignment script is empty')
            script.write_text(transcript, encoding='utf-8')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(source), '-map', '0:a:0',
                        '-ac', '1', '-ar', str(RATE), '-c:a', 'pcm_s16le', str(wav)], check=True)
        with wave.open(str(wav), 'rb') as audio:
            duration = audio.getnframes() / RATE
        if not duration:
            raise ValueError('the audio stream is empty')
        response = transcribe(wav, model, language, script)
        words = timed_words(response, duration)
        turns = diarize(wav, options.speakers, options.threshold, options.threads)
    assign_speakers(words, turns)
    save(destination, response, model, response.get('language') or language, duration, words, turns)
    print(destination)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f'audio-align: {error}')
