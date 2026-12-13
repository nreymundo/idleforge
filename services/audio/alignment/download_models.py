import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path


ASSETS = (
    (
        'diarization/segmentation.onnx',
        'https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/'
        '9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx',
        '220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079',
    ),
    (
        'diarization/embedding.onnx',
        'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/'
        '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx',
        '53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b',
    ),
    (
        'stt/Qwen3-ForcedAligner/qwen3-forced-aligner-0.6b-q8_0.gguf',
        'https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/'
        'd10b30545a7488e023baf7e34833c26a431734d7/Qwen3-ForcedAligner-0.6B-GGUF/'
        'qwen3-forced-aligner-0.6b-q8_0.gguf',
        'd37d7be5f34ee71a495fe7f391267f1cab88e91b7b7b257df07061eecdea936e',
    ),
)


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    for relative, url, expected in ASSETS:
        target = Path('/models') / relative
        if target.is_file() and digest(target) == expected:
            print(f'Verified {target}')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            staged = Path(directory) / 'download'
            subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error',
                            '--output', str(staged), url], check=True)
            if digest(staged) != expected:
                raise ValueError(f'SHA-256 mismatch for {target}')
            staged.replace(target)
        print(f'Installed {target}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'audio-align-models: {error}')
