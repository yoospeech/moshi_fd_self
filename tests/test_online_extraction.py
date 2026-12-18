"""Check channel loading, extraction routing, and microbatch boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from full_duplex.alignment import OnlineExtractionBatches
from full_duplex.dataset import OnlineAudioDataset


class OnlineTests(unittest.TestCase):
    def test_moshi_word_interleaver_keeps_audio_clock(self):
        dataset = object.__new__(OnlineAudioDataset)
        dataset.tokenizer = Mock()
        dataset.tokenizer.encode.side_effect = lambda word, **_: {
            'first': [1, 2, 3, 4], 'next': [5, 6]
        }[word]
        dataset.frame_rate = 12.5
        dataset.text_padding_id, dataset.text_epad_id = 10, 11
        tokens = dataset._moshi_text_stream(
            [['first', [0.08, 0.4], 'ASSISTANT'],
             ['next', [0.24, 0.48], 'ASSISTANT']], 6,
        )
        self.assertEqual(tokens.tolist(), [11, 1, 2, 5, 6, 10])

    def test_audio_path_only_and_channel_defaults(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / 'input.jsonl'
            manifest.write_text(json.dumps({'audio_path': 'sample.wav'}) + '\n')
            with patch('full_duplex.dataset.sphn.durations', return_value=[1.0]):
                dataset = OnlineAudioDataset(manifest, Mock(), text_padding_id=10,
                                             text_epad_id=11, min_duration=0)
            audio = torch.stack([torch.ones(24000), torch.zeros(24000)]).numpy()
            with patch('full_duplex.dataset.sphn.read', return_value=(audio, 24000)):
                item = dataset[0]
            self.assertEqual(item['waveform'].sum().item(), 0)
            self.assertEqual(item['assistant_waveform'].sum().item(), 24000)
            self.assertIsNone(item['text'])

    def test_duration_boundaries_and_limit_before_split(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / 'input.jsonl'
            rows = [{'audio_path': f'{i}.wav', 'duration': 999} for i in range(5)]
            manifest.write_text('\n'.join(json.dumps(row) for row in rows))
            with patch('full_duplex.dataset.sphn.durations', return_value=[4, 5, 45, 46]) as probe, \
                 patch('full_duplex.dataset.sphn.read') as decode:
                dataset = OnlineAudioDataset(manifest, Mock(), text_padding_id=10,
                                             text_epad_id=11, min_duration=5,
                                             max_duration=45, limit=4)
            probe.assert_called_once_with([str(Path(root) / f'{i}.wav') for i in range(4)])
            decode.assert_not_called()
            self.assertEqual([row['audio_path'] for row in dataset.entries], ['1.wav', '2.wav'])
            self.assertEqual([row['duration'] for row in dataset.entries], [5, 45])
            self.assertEqual(dataset.rejected, {'duration': 2})
            self.assertAlmostEqual(dataset.filtered_hours, 50 / 3600)

    def test_all_rejected_and_unreadable_audio_fail_early(self):
        with tempfile.TemporaryDirectory() as root:
            manifest = Path(root) / 'input.jsonl'
            manifest.write_text(json.dumps({'audio_path': 'sample.wav'}))
            for duration, message in [(201, 'after duration filtering'),
                                      (None, 'sample.wav'), (float('nan'), 'sample.wav')]:
                with self.subTest(duration=duration), \
                     patch('full_duplex.dataset.sphn.durations', return_value=[duration]):
                    with self.assertRaisesRegex(ValueError, message):
                        OnlineAudioDataset(manifest, Mock(), text_padding_id=10, text_epad_id=11)

    def test_invalid_duration_limits(self):
        for minimum, maximum in [(-1, 10), (10, 5), (0, 0), (0, float('nan'))]:
            with self.subTest(minimum=minimum, maximum=maximum):
                with self.assertRaisesRegex(ValueError, 'duration limits'):
                    OnlineAudioDataset('unused.jsonl', Mock(), text_padding_id=10,
                                       text_epad_id=11, min_duration=minimum, max_duration=maximum)

    def test_mixed_routing_and_partial_batch(self):
        class Inputs(dict):
            def to(self, *args, **kwargs):
                return self

        class Processor:
            def apply_transcription_request(self, audio, **kwargs):
                self.size = len(audio)
                return Inputs(input_features=torch.zeros(len(audio), 1),
                              attention_mask=torch.ones(len(audio), 1), audio_chunk_index=None)

            def decode(self, *args, **kwargs):
                return ['inferred'] * self.size

            def align_word_timestamps(self, texts, *args, **kwargs):
                return [{'chunks': [{'text': text, 'timestamp': (0.2, 0.4)}]} for text in texts]

        dataset = object.__new__(OnlineAudioDataset)
        dataset.tokenizer = Mock()
        dataset.tokenizer.encode.return_value = [3]
        dataset.frame_rate = 12.5
        dataset.sample_rate = 24000
        from full_duplex.filtering import AlignmentFilter
        dataset.alignment_filter = AlignmentFilter(min_duration=0, min_words=1)
        dataset.text_padding_id, dataset.text_epad_id = 10, 11
        model = Mock(device='cpu', dtype=torch.float32)
        model.generate.return_value = SimpleNamespace(sequences=None, alignment_logits=None)
        raw = [{'id': str(i), 'waveform': torch.zeros(24000),
                'assistant_waveform': torch.zeros(24000), 'language': 'en',
                'text': 'provided' if i == 1 else None} for i in range(3)]
        batches = list(OnlineExtractionBatches([raw], dataset, Processor(), model, 2))
        self.assertEqual([x['waveforms'].shape[0] for x in batches], [2, 1])
        self.assertEqual(batches[0]['ids'] + batches[1]['ids'], ['0', '1', '2'])
        model.generate.assert_called_once()
        model.model.encoder.assert_called_once()
        self.assertTrue((batches[0]['assistant_text_tokens'][:, 2] == 3).all())


if __name__ == '__main__':
    unittest.main()
