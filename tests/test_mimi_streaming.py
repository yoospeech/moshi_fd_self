"""Streaming assembly must preserve frames without capturing CUDA graphs."""

import contextlib
import unittest
from types import SimpleNamespace

import torch
from moshi.utils.compile import _is_cuda_graph_enabled

from full_duplex.train import online_streams


class FakeMimi(torch.nn.Module):
    frame_size = 1920
    sample_rate = 24000
    online_chunk_seconds = 0.16

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
        self.offset = 0
        self.seen = []

    @contextlib.contextmanager
    def streaming(self, batch_size):
        self.offset = 0
        yield

    def encode(self, wav):
        if _is_cuda_graph_enabled():
            raise AssertionError('Mimi graph capture must be disabled in training')
        self.seen.append(wav.shape[-1])
        frames = wav.shape[-1] // self.frame_size
        codes = torch.arange(self.offset, self.offset+frames).view(1, 1, -1)
        self.offset += frames
        return codes.expand(wav.shape[0], 4, -1)


class MimiStreamingTests(unittest.TestCase):
    def test_partial_chunk_frames_and_graph_capture(self):
        samples = 10 * 1920 + 50
        batch = {
            'assistant_text_tokens': torch.full((1, 11), 10),
            'audio_frame_lengths': torch.tensor([11]),
            'assistant_text_frame_lengths': torch.tensor([11]),
            'waveforms': torch.zeros(1, 1, samples),
            'assistant_waveforms': torch.zeros(1, 1, samples),
        }
        mimi = FakeMimi()
        config = SimpleNamespace(num_codebooks=4, delays=[0, 0, 1, 1, 1, 0, 1, 1, 1],
                                 text_padding_id=10)
        result = online_streams(batch, mimi, torch.device('cpu'), config)
        self.assertEqual(mimi.seen, [3840] * 6)
        self.assertEqual(result.shape, (1, 9, 12))
        self.assertEqual(result[0, 1, :11].tolist(), list(range(11)))
        self.assertEqual(result[0, 5, :11].tolist(), list(range(11)))
        self.assertEqual(result[0, 1, 11].item(), -1)


if __name__ == '__main__':
    unittest.main()
