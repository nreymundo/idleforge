import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


OUTPUTS = Path('/outputs')
MODELS = Path('/opt/models')
VAD_RATE = 16000


def input_file(path: Path) -> Path:
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'not an input file: {path}')
    return path


def output_path(path: Path) -> Path:
    path = (OUTPUTS / path).resolve()
    if not path.is_relative_to(OUTPUTS) or path == OUTPUTS:
        raise ValueError(f'choose a new path under {OUTPUTS}: {path}')
    return path


@contextmanager
def new_file(path: Path, suffix: str) -> Iterator[Path]:
    if path.suffix.lower() != suffix:
        raise ValueError(f'output must end in {suffix}: {path}')
    if path.exists():
        raise FileExistsError(f'output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=path.parent) as tmp:
        staged = Path(tmp) / f'result{suffix}'
        yield staged
        path.hardlink_to(staged)


def ffmpeg_wav(source: Path, target: Path, *, rate: int, channels: int,
               codec: str = 'pcm_s16le', normalize: bool = False) -> None:
    args = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
            '-i', source, '-map', '0:a:0', '-map_metadata', '-1']
    if normalize:
        args += ['-af', 'aformat=channel_layouts=stereo,loudnorm=I=-23:TP=-2:LRA=11']
    subprocess.run([*args, '-ac', str(channels), '-ar', str(rate), '-c:a', codec, target],
                   check=True)


def extract(source: Path, target: Path) -> None:
    with new_file(target, '.wav') as staged:
        ffmpeg_wav(source, staged, rate=48000, channels=2, codec='pcm_s24le', normalize=True)


def separate(source: Path, target: Path) -> None:
    with new_file(target, '.wav') as staged:
        model = '955717e8'
        subprocess.run([sys.executable, '-m', 'demucs.separate', '-d', 'cpu', '-n', model,
                        '--repo', MODELS / 'demucs', '--two-stems', 'vocals', '--int24',
                        '--filename', '{stem}.{ext}', '-o', staged.parent, '--', source], check=True)
        (staged.parent / model / 'vocals.wav').rename(staged)


def denoise(source: Path, target: Path) -> None:
    import torchaudio
    from df.enhance import enhance, init_df

    with new_file(target, '.wav') as staged:
        # The upstream environment logger probes a Git checkout, not present in the image.
        model, state, _ = init_df(str(MODELS / 'DeepFilterNet3'), log_level='none', log_file=None)
        decoded = staged.parent / 'decoded.wav'
        rate = state.sr()
        ffmpeg_wav(source, decoded, rate=rate, channels=1, codec='pcm_f32le')
        audio, _ = torchaudio.load(decoded)
        cleaned = enhance(model, state, audio)
        torchaudio.save(staged, cleaned, rate, encoding='PCM_S', bits_per_sample=24)


def write_json(path: Path, data: object) -> None:
    with new_file(path, '.json') as staged:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def segment(source: Path, target: Path, threshold: float, max_seconds: float) -> None:
    import torchaudio
    from silero_vad import get_speech_timestamps, load_silero_vad

    target.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix='.restore-', dir=target) as tmp:
        decoded = Path(tmp) / 'decoded.wav'
        ffmpeg_wav(source, decoded, rate=VAD_RATE, channels=1)
        audio, _ = torchaudio.load(decoded, normalize=False)
        samples = audio[0].float().mul_(1 / 32768)
        regions = get_speech_timestamps(samples, load_silero_vad(), sampling_rate=VAD_RATE,
                                        threshold=threshold, max_speech_duration_s=max_seconds)

    segments = []
    for i, region in enumerate(regions, 1):
        start, end = region['start'], region['end']
        name = f'{i:05d}.wav'
        torchaudio.save(target / name, audio[:, start:end], VAD_RATE, encoding='PCM_S',
                        bits_per_sample=16)
        segments.append({'file': name, 'start_sample': start, 'end_sample': end,
                         'start_seconds': start / VAD_RATE, 'end_seconds': end / VAD_RATE})
    write_json(target / 'segments.json', {'sample_rate': VAD_RATE, 'segments': segments})


def request_transcription(source: Path) -> dict:
    url = os.environ.get('AUDIO_TRANSCRIPTION_URL', 'http://127.0.0.1:18079/v1/audio/transcriptions')
    quoted = str(source).replace('\\', '\\\\').replace('"', '\\"')
    result = subprocess.run(['curl', '--fail', '--silent', '--show-error', '--connect-timeout', '10',
                             '--max-time', '600', '--form-string', 'model=parakeet',
                             '--form', f'file=@"{quoted}"', '--url', url],
                            check=True, stdout=subprocess.PIPE)
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or not isinstance(data.get('text'), str):
        raise ValueError('transcription endpoint did not return a JSON text field')
    return data


def transcribe(source: Path, target: Path) -> None:
    with new_file(target, '.json') as staged:
        if source.is_dir():
            manifest = json.loads((source / 'segments.json').read_text(encoding='utf-8'))
            for entry in manifest['segments']:
                audio = input_file(source / entry['file'])
                if audio.parent != source:
                    raise ValueError(f'segment must be in {source}: {audio}')
                entry['text'] = request_transcription(audio)['text']
            data = {'text': ' '.join(x['text'] for x in manifest['segments'] if x['text']), **manifest}
        else:
            data = request_transcription(input_file(source))
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def vad_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='speech probability threshold (default: 0.5)')
    parser.add_argument('--max-segment-seconds', type=float, default=25,
                        help='split long speech stretches (default: 25 seconds)')


def main() -> None:
    parser = argparse.ArgumentParser(description='CPU audio restoration and speech segmentation.',
                                     epilog='Relative inputs use /inputs; relative outputs use /outputs. '
                                            'Existing outputs are not overwritten.')
    commands = parser.add_subparsers(dest='command', required=True)
    for name, description, output in [
        ('extract', 'extract first audio track and normalize loudness with FFmpeg', 'new WAV file'),
        ('separate', 'extract vocals with Demucs', 'new WAV file'),
        ('denoise', 'denoise mono speech with DeepFilterNet3', 'new WAV file'),
        ('segment', 'write Silero speech clips and a timestamp manifest', 'new directory'),
        ('transcribe', 'transcribe audio or a Silero segment directory with Parakeet', 'new JSON file'),
        ('run', 'extract, denoise and segment; optionally separate vocals and transcribe', 'new directory'),
    ]:
        command = commands.add_parser(name, help=description)
        command.add_argument('source', type=Path, help='input file or, for transcribe, segment directory')
        command.add_argument('target', type=Path, help=output)
        if name in ('segment', 'run'):
            vad_options(command)
        if name == 'run':
            command.add_argument('--vocals', action='store_true', help='separate vocals before denoising')
            command.add_argument('--transcribe', action='store_true', help='transcribe speech clips')
    args = parser.parse_args()

    if args.command in ('segment', 'run'):
        if not 0 < args.threshold < 1:
            parser.error('--threshold must be between 0 and 1')
        if not 1 <= args.max_segment_seconds < float('inf'):
            parser.error('--max-segment-seconds must be finite and at least 1')

    try:
        target = output_path(args.target)
        if args.command == 'transcribe':
            transcribe(args.source.resolve(strict=True), target)
        else:
            source = input_file(args.source)
            if args.command == 'extract':
                extract(source, target)
            elif args.command == 'separate':
                separate(source, target)
            elif args.command == 'denoise':
                denoise(source, target)
            elif args.command == 'segment':
                segment(source, target, args.threshold, args.max_segment_seconds)
            else:
                target.mkdir(parents=True)
                normalized = target / 'normalized.wav'
                extract(source, normalized)
                speech = normalized
                if args.vocals:
                    speech = target / 'vocals.wav'
                    separate(normalized, speech)
                cleaned = target / 'denoised.wav'
                denoise(speech, cleaned)
                clips = target / 'segments'
                segment(cleaned, clips, args.threshold, args.max_segment_seconds)
                if args.transcribe:
                    transcribe(clips, target / 'transcript.json')
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'audio-restore: {error}\n')
    print(target)


if __name__ == '__main__':
    main()
