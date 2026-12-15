import unittest
from unittest.mock import Mock, patch

import manager


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(manager, 'parked_marker'))
        self.gaming = self.enterContext(patch.object(manager, 'blocked', return_value=False))
        self.enterContext(patch.dict(manager.BUDGETS, {'comfyui_auto': 24576, 'audiocpp_auto': 16384}))
        self.cache = manager.WarmQwen()
        self.backend = Mock(status='running', attrs={'State': {'Health': {'Status': 'healthy'}}})
        self.backend.exec_run.return_value = Mock(exit_code=0, output=b'20000\n')
        self.cache.park(self.backend)

    def test_return_from_audio_reuses_same_model(self):
        self.assertIsNone(self.cache.prepare('audiocpp_auto'))
        self.assertIs(self.cache.prepare('qwen4'), self.backend)
        self.backend.stop.assert_not_called()
        self.assertIsNone(self.cache.backend)

    def test_recheck_budget_on_media_switch(self):
        self.cache.prepare('audiocpp_auto')
        self.cache.prepare('comfyui_auto')
        self.backend.remove.assert_called_once()

    def test_exclusive_or_unknown_memory(self):
        for model in ('qwen4-full', 'qwen4-balanced', 'glm53', 'audiocpp_auto'):
            with self.subTest(model=model):
                self.cache.park(self.backend)
                self.backend.exec_run.return_value.output = b'N/A'
                self.cache.prepare(model)
                self.assertIsNone(self.cache.backend)

    def test_expiry_and_gaming(self):
        self.cache.expires = 0
        self.cache.maintain()
        self.assertIsNone(self.cache.backend)
        self.cache.park(self.backend)
        self.gaming.return_value = True
        self.cache.maintain()
        self.assertIsNone(self.cache.backend)
