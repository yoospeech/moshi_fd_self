import unittest
from demo_server import session_settings


class DemoSettingsTests(unittest.TestCase):
    def setUp(self):
        self.defaults = dict(text_repetition_penalty=1.1, text_repetition_window=64,
                             audio_repetition_penalty=1.02, audio_repetition_window=16,
                             greedy=True)

    def test_defaults_and_per_session_override(self):
        self.assertEqual(session_settings({}, self.defaults), self.defaults)
        result = session_settings({'text_repetition_penalty':'1.2',
                                   'audio_repetition_window':'8','greedy':'false'}, self.defaults)
        self.assertEqual(result['text_repetition_penalty'], 1.2)
        self.assertEqual(result['audio_repetition_window'], 8)
        self.assertFalse(result['greedy'])
        self.assertEqual(self.defaults['text_repetition_penalty'], 1.1)

    def test_invalid_values(self):
        for key, value in [('text_repetition_penalty','nan'),('audio_repetition_penalty','inf'),
                           ('text_repetition_penalty','.5'),('audio_repetition_penalty','11'),
                           ('text_repetition_window','0'),('audio_repetition_window','4097'),
                           ('text_repetition_window','1.5'),('greedy','yes')]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                session_settings({key:value}, self.defaults)
