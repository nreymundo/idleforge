import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi import HTTPException

import audio


def wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\0\0")
    return buffer.getvalue()


class AudioTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.enterContext(patch.object(audio, "ROOT", self.root))

    def test_library_name_resolves_only_for_owner_and_gpu_speech(self):
        with patch.object(audio, "artifact", return_value={"id": "preview"}):
            audio._publish_voice("alice", "narrator", wav(), wav(), model="breeze-tts", transcript="Known words")

        original = {"voice": "narrator", "model": "breeze-tts", "input": "New words"}
        resolved = audio.resolve_speech_voice("alice", original)
        path = resolved["voice_ref"]["path"]
        self.assertEqual((self.root / "data/audio" / path.lstrip("/")).read_bytes(), wav())
        self.assertNotIn("voice", resolved)
        self.assertEqual(resolved["reference_text"], "Known words")
        self.assertEqual(audio.resolve_speech_voice("bob", original), original)
        with self.assertRaises(HTTPException) as error:
            audio.resolve_speech_voice("alice", {**original, "model": "kokoro"})
        self.assertEqual(error.exception.status_code, 422)

    def test_clone_rejects_reference_symlink_outside_inputs_before_inference(self):
        (self.root / "inputs").mkdir()
        (self.root / "outside.wav").write_bytes(wav())
        (self.root / "inputs/ref.wav").symlink_to(self.root / "outside.wav")
        with patch.object(audio, "_speech") as speech, self.assertRaises(HTTPException) as error:
            audio.clone_voice("alice", {"name": "clone", "reference": "inputs/ref.wav", "transcript": "Hello"})
        self.assertEqual(error.exception.status_code, 422)
        speech.assert_not_called()

    def test_generation_preserves_gaming_denial_and_does_not_save_artifact(self):
        denied = httpx.Response(503, json={"error": {"code": "gaming_active"}}, headers={"Retry-After": "30"})
        with patch.object(audio.httpx, "request", return_value=denied), self.assertRaises(HTTPException) as error:
            audio.generate_music("alice", {"prompt": "quiet strings"})
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(error.exception.headers["Retry-After"], "30")
        self.assertFalse((self.root / "outputs").exists())

    def test_generation_rejects_corrupt_upstream_audio(self):
        response = httpx.Response(200, json={"audio": "!bad!"})
        with patch.object(audio.httpx, "request", return_value=response), self.assertRaises(HTTPException) as error:
            audio.generate_effects("alice", {"prompt": "wind"})
        self.assertEqual(error.exception.status_code, 502)
        self.assertFalse((self.root / "outputs").exists())


if __name__ == "__main__":
    unittest.main()
