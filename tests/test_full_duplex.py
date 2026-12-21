"""Offline regression checks: python -m unittest discover -s tests -v."""

from contextlib import nullcontext
import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from full_duplex.dataset import DailyTalkDataset, TextAlignmentCollision
from full_duplex.model import (
    FullDuplexConfig, MoshiFullDuplexModel, masked_multistream_loss,
)
from full_duplex.inference import (
    generate_assistant_text, generate_assistant, load_config, run_stream, fit_duration,
    render_tokens, WordHistory,
)
from full_duplex.train import acoustic_prompt_mask, resolve_model_source
from moshi.models.lm_utils import _delay_sequence


class AlignmentTests(unittest.TestCase):
    def test_manifest_target_and_audio_channel(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return {" assistant": [2]}[text]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "0.json").write_text(json.dumps({"alignments": [
                ["assistant", [.8, 1.0], "SPEAKER_MAIN"]
            ]}))
            manifest = root / "manifest.jsonl"
            manifest.write_text(json.dumps({
                "path": "0.wav", "duration": 2, "user_channel": 0,
                "assistant_channel": 1,
            }) + "\n")
            ds = DailyTalkDataset(
                manifest, Tokenizer(), text_padding_id=10, text_epad_id=11,
                min_duration=0, min_words=1, min_words_per_second=0,
                min_speech_coverage=0, max_speech_coverage=1,
            )
            audio = torch.stack([torch.ones(48000), torch.zeros(48000)]).numpy()
            with patch("full_duplex.dataset.sphn.read", return_value=(audio, 24000)):
                item = ds[0]
            self.assertTrue((item["waveform"] == 1).all())
            self.assertTrue((item["assistant_waveform"] == 0).all())
            self.assertEqual(item["assistant_text_tokens"][10].item(), 2)

    def test_padding_and_collision(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return {" multi": [1, 2], " next": [3]}[text]

        ds = object.__new__(DailyTalkDataset)
        ds.tokenizer = Tokenizer()
        ds.frame_rate = 12.5
        ds.text_padding_id, ds.text_epad_id = 10, 11
        user = [["multi", [0, .2], "SPEAKER_USER"],
                ["next", [.24, .4], "SPEAKER_USER"]]
        a = ds._aligned_text_stream(user, 8)
        self.assertEqual(a.tolist(), [11, 1, 2, 3, 10, 10, 10, 10])
        user[1][1][0] = .16
        with self.assertRaises(TextAlignmentCollision):
            ds._aligned_text_stream(user, 8)


class TranscriptTests(unittest.TestCase):
    def test_boundaries_and_subwords(self):
        class Tokenizer(list):
            def decode(self, ids, **kwargs):
                return "".join(self[i] for i in ids)

        cfg = SimpleNamespace(text_padding_id=5, text_epad_id=6, frame_rate=12.5)
        ids = [6, 0, 5, 6, 1, 2, 6, 3, 6, 4]
        text, events = render_tokens(ids, Tokenizer(["The", "s", "olar", " energy", "."]), cfg)
        self.assertEqual(text, "The solar energy.")
        self.assertEqual([event["id"] for event in events], ids)

    def test_penalty_only_at_word_start(self):
        history = WordHistory(SimpleNamespace(text_padding_id=5, text_epad_id=6))
        for token in [0, 1, 6, 2, 6, 0, 1, 6, 5]:
            history.observe(token)
        logits = torch.zeros(7)
        self.assertEqual(history.adjust(logits, 3).tolist(), [0, 0, -3, 0, 0, 0, 0])
        history.observe(3)
        self.assertEqual(history.adjust(logits, 3).tolist(), [0] * 7)


class DurationTests(unittest.TestCase):
    def test_session_length(self):
        audio = torch.tensor([1., 2., 3.])
        self.assertIs(fit_duration(audio, 2, None), audio)
        self.assertEqual(fit_duration(audio, 2, 1).tolist(), [1., 2.])
        self.assertEqual(fit_duration(audio, 2, 2.5).tolist(), [1., 2., 3., 0., 0.])
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fit_duration(audio, 2, invalid)


class ModelTests(unittest.TestCase):
    def test_moshi_interleaving_delay_for_both_audio_streams(self):
        cfg = FullDuplexConfig(num_codebooks=4, acoustic_delay_steps=1)
        self.assertEqual(cfg.delays, [0, 0, 1, 1, 1, 0, 1, 1, 1])
        raw = torch.arange(9 * 4).view(1, 9, 4)
        initial = torch.full((1, 9, 1), 99, dtype=torch.long)
        delayed = _delay_sequence(cfg.delays, raw, initial)
        for stream in (0, 1, 5):
            torch.testing.assert_close(delayed[:, stream], raw[:, stream])
        for stream in (2, 3, 4, 6, 7, 8):
            self.assertEqual(delayed[0, stream, 0].item(), 99)
            torch.testing.assert_close(
                delayed[0, stream, 1:], raw[0, stream, :-1]
            )

    def test_half_batch_is_text_only(self):
        torch.manual_seed(7)
        mask = acoustic_prompt_mask(4, 0.5, device="cpu")
        self.assertEqual(mask.sum().item(), 2)
        self.assertEqual((~mask).sum().item(), 2)

    def test_models_directory_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "models"
            path, repository = resolve_model_source(
                str(root / "SmolLM2-135M"), str(root)
            )
            self.assertEqual(path, root / "SmolLM2-135M")
            self.assertEqual(repository, "HuggingFaceTB/SmolLM2-135M")
            path.mkdir(parents=True)
            existing, repository = resolve_model_source(str(path), str(root))
            self.assertEqual(existing, path)
            self.assertEqual(repository, "HuggingFaceTB/SmolLM2-135M")
            for filename in ("config.json", "tokenizer.json", "model.safetensors"):
                (path / filename).touch()
            complete, repository = resolve_model_source(str(path), str(root))
            self.assertEqual(complete, path)
            self.assertIsNone(repository)

    def test_inference_rejects_incompatible_delay_pattern(self):
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.json"
            base = {
                "text_context_mode": "moshi",
                "text_delay_seconds": 0.08,
                "acoustic_delay_steps": 1,
            }
            config_path.write_text(json.dumps(base))
            args = SimpleNamespace(
                checkpoint=str(Path(directory) / "checkpoint.pt"),
                config=str(config_path),
                model=None,
            )
            self.assertEqual(load_config(args).delays, [0, 0, 1, 1, 1, 0, 1, 1, 1])
            base["acoustic_delay_steps"] = 2
            config_path.write_text(json.dumps(base))
            with self.assertRaisesRegex(ValueError, "expected"):
                load_config(args)

    @torch.inference_mode()
    def test_lfm3_cached_frames_across_sliding_window(self):
        from transformers import Lfm3Config, Lfm3ForCausalLM

        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as directory:
            Lfm3ForCausalLM(Lfm3Config(
                vocab_size=32, hidden_size=32, intermediate_size=64,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                num_hidden_layers=4, sliding_window=4, pad_token_id=0,
                layer_types=["conv", "full_attention", "conv", "sliding_attention"],
            )).save_pretrained(directory)
            cfg = FullDuplexConfig(
                temporal_model=directory, text_card=34, text_padding_id=32,
                text_epad_id=33, audio_card=16, depformer_dim=32,
                depformer_heads=4, depformer_layers=1, depformer_ffn_dim=64,
            )
            model = MoshiFullDuplexModel(cfg, device="cpu", dtype=torch.float32).eval()
            frames = torch.randint(0, 16, (1, model.num_codebooks, 12))
            frames[:, :, 3:5] = model.zero_token_id
            expected, logits = model.forward_text(frames)
            cache = {}
            for index in range(frames.shape[-1]):
                hidden, scores = model.forward_text(frames[:, :, index:index + 1], cache_state=cache)
                torch.testing.assert_close(hidden[:, 0], expected[:, index], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(scores[:, :, 0], logits[:, :, index], atol=1e-5, rtol=1e-5)

    def test_inference_training_parity_and_gradients(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as directory:
            LlamaForCausalLM(LlamaConfig(
                vocab_size=32, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=2,
            )).save_pretrained(directory)
            cfg = FullDuplexConfig(
                temporal_model=directory, text_card=34,
                text_padding_id=32, text_epad_id=33, audio_card=16,
                depformer_dim=32, depformer_heads=4, depformer_layers=2,
                depformer_ffn_dim=64,
            )
            model = MoshiFullDuplexModel(cfg, device="cpu", dtype=torch.float32)
            model.eval()
            self.assertEqual(cfg.delays, [0, 0, 1, 1, 1, 0, 1, 1, 1])
            causal_probe = torch.randint(0, 16, (1, 9, 12))
            with torch.no_grad():
                reference = model.forward_training(
                    causal_probe, predict_audio=False
                )[0]
                changed = causal_probe.clone()
                changed[:, 1, 4] = (changed[:, 1, 4] + 1) % cfg.audio_card
                current = model.forward_training(changed, predict_audio=False)[0]
                self.assertTrue(torch.isfinite(current[:, 0, 4]).all())
                changed = causal_probe.clone()
                changed[:, 1:, 5:] = (changed[:, 1:, 5:] + 1) % cfg.audio_card
                future = model.forward_training(changed, predict_audio=False)[0]
            audio = torch.randint(0, 16, (1, 4, 8))
            observed = []
            forward = model.forward_text

            def record(prefix):
                result = forward(prefix)
                observed.append(result[1][:, :, -1].clone())
                return result

            model.forward_text = record
            a = generate_assistant_text(
                model, audio, cfg, temperature=0, top_k=0, greedy=True,
            )
            model.forward_text = forward
            self.assertEqual(len(a), 8)
            generated_text, generated_audio = generate_assistant(
                model, audio[:, :, :3], cfg,
                text_temperature=0, text_top_k=0,
                audio_temperature=0, audio_top_k=0, greedy=True,
            )
            self.assertEqual(len(generated_text), 3)
            self.assertEqual(generated_audio.shape, (1, 4, 3))
            self.assertTrue((generated_audio >= 0).all())
            cached_text, cached_audio = generate_assistant(
                model, audio[:, :, :3], cfg,
                text_temperature=0, text_top_k=0,
                audio_temperature=0, audio_top_k=0, greedy=True,
                use_cache=True,
            )
            self.assertEqual(cached_text, generated_text)
            torch.testing.assert_close(cached_audio, generated_audio)
            from full_duplex.streaming import StreamingGenerator
            streaming = StreamingGenerator(model)
            emitted = [streaming.step(audio[:, :, t:t + 1]) for t in range(3)]
            emitted = [item for item in emitted if item is not None]
            self.assertEqual([item[0] for item in emitted], generated_text[:2])
            torch.testing.assert_close(torch.cat([item[1] for item in emitted], -1), generated_audio[:, :, :2])
            penalties = dict(text_repetition_penalty=1.3, text_repetition_window=2,
                             audio_repetition_penalty=1.4, audio_repetition_window=2)
            penalized_text, penalized_audio = generate_assistant(
                model, audio, cfg, text_temperature=0, text_top_k=0,
                audio_temperature=0, audio_top_k=0, greedy=True,
                use_cache=True, **penalties,
            )
            penalized_stream = StreamingGenerator(model, **penalties)
            emitted = [penalized_stream.step(audio[:, :, t:t + 1]) for t in range(audio.shape[-1])]
            emitted = [item for item in emitted if item is not None]
            self.assertEqual([item[0] for item in emitted], penalized_text[:-1])
            torch.testing.assert_close(torch.cat([item[1] for item in emitted], -1), penalized_audio[:, :, :-1])
            # Check numerical equivalence, not just argmax equality.
            probe = model._get_initial_token().expand(1, -1, 5).clone()
            probe[:, 0] = torch.randint(0, cfg.text_card, (1, 5))
            probe[:, 1:] = torch.randint(0, cfg.audio_card, (1, 8, 5))
            cache = {}
            with torch.inference_mode():
                full_hidden, full_logits = model.forward_text(probe)
                for index in range(5):
                    hidden, logits = model.forward_text(
                        probe[:, :, index:index + 1], cache_state=cache,
                    )
                    torch.testing.assert_close(hidden, full_hidden[:, index:index + 1], atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(logits, full_logits[:, :, index:index + 1], atol=1e-5, rtol=1e-5)

            calls = []

            def encode(chunk):
                calls.append("encode")
                index = int(chunk[0, 0, 0])
                return audio[:, :, index:index + 1]

            def decode(codes):
                calls.append("decode")
                return codes

            mimi = SimpleNamespace(
                frame_size=2, streaming=lambda batch_size: nullcontext(),
                encode=encode, decode=decode,
            )
            streamed_text, streamed_audio = run_stream(
                model, mimi, torch.tensor([0, 0, 1, 1, 2]), "cpu", cfg, [],
                text_temperature=0, text_top_k=0,
                audio_temperature=0, audio_top_k=0, greedy=True,
            )
            self.assertEqual(calls, ["encode", "encode", "decode", "encode", "decode", "decode"])
            self.assertEqual(streamed_text, generated_text)
            torch.testing.assert_close(streamed_audio, generated_audio)
            # Llama's EOS may occur midstream. Subsequent frames still sample text.
            eos = model.transformer.config.eos_token_id
            pieces = iter([eos, cfg.text_epad_id, 7])

            def sample(logits, **kwargs):
                return next(pieces) if logits.numel() == cfg.text_card else 0

            with patch("full_duplex.inference.sample_text", side_effect=sample):
                continued, _ = generate_assistant(
                    model, audio[:, :, :3], cfg,
                    text_temperature=0, text_top_k=0,
                    audio_temperature=0, audio_top_k=0, greedy=True,
                )
            self.assertEqual(continued, [eos, cfg.text_epad_id, 7])
            # Replay generated raw streams through training: every greedy
            # prediction must match, including delay startup and flush frames.
            replay = torch.full((1, 9, 4), -1, dtype=torch.long)
            replay[:, 0] = cfg.text_padding_id
            replay[0, 0, :3] = torch.tensor(generated_text)
            replay[:, 1:5, :3] = generated_audio
            replay[:, 5:, :3] = audio[:, :, :3]
            replay_text, _, replay_audio, _ = model.forward_training(replay)
            torch.testing.assert_close(
                replay_text[0, 0, :3].argmax(-1), torch.tensor(generated_text)
            )
            torch.testing.assert_close(
                replay_audio[:, :, :3].argmax(-1), generated_audio
            )
            streams = torch.full((1, 9, 8 + max(cfg.delays)), -1, dtype=torch.long)
            streams[:, 0] = cfg.text_padding_id
            streams[0, 0, :8] = torch.tensor(a)
            streams[:, 5:, :8] = audio
            logits, mask, audio_logits, audio_mask = model.forward_training(streams)
            for t in range(8):
                self.assertTrue(mask[0, 0, t])
                torch.testing.assert_close(logits[0, 0, t], observed[t][0, 0], atol=1e-5, rtol=1e-5)
            # The reference inference has no assistant feedback. Test parity
            # with identical inputs, then separately exercise audio training.
            self.assertFalse(audio_mask.any())
            empty_loss, empty_metrics = masked_multistream_loss(
                logits, mask, streams, audio_logits=audio_logits, audio_mask=audio_mask,
            )
            self.assertTrue(torch.isfinite(empty_loss))
            self.assertEqual(empty_metrics['loss/assistant_audio'].item(), 0)
            streams[:, 1:5, :8] = torch.randint(0, 16, (1, 4, 8))
            logits, mask, audio_logits, audio_mask = model.forward_training(streams)
            self.assertEqual(audio_logits.shape, (1, 4, streams.shape[-1], 16))
            self.assertTrue(audio_mask[:, :, :8].all())
            text_logits, text_mask, no_audio_logits, no_audio_mask = (
                model.forward_training(streams, predict_audio=False)
            )
            torch.testing.assert_close(text_logits, logits)
            torch.testing.assert_close(text_mask, mask)
            self.assertIsNone(no_audio_logits)
            self.assertIsNone(no_audio_mask)
            loss, before = masked_multistream_loss(
                logits, mask, streams, audio_logits=audio_logits, audio_mask=audio_mask,
            )
            user_changed = streams.clone()
            user_changed[:, 5:] = 0
            same_loss, metrics = masked_multistream_loss(
                logits, mask, user_changed, audio_logits=audio_logits, audio_mask=audio_mask,
            )
            torch.testing.assert_close(loss, same_loss)
            self.assertFalse(any('user_audio' in key for key in metrics))
            for rq in range(1, 5):
                self.assertIn(f"assistant_rq_accuracy_{rq}", metrics)
            # Future feedback must not alter earlier temporal predictions.
            future_streams = streams.clone()
            future_streams[:, 1:5, 4:] = 0
            future_logits = model.forward_training(future_streams)[0]
            torch.testing.assert_close(logits[:, :, :5], future_logits[:, :, :5])
            self.assertGreater((logits - model.forward_training(
                streams.clone().index_fill(1, torch.arange(1, 5), -1)
            )[0]).abs().sum().item(), 0)
            changed = streams.clone()
            changed[:, 0] = (changed[:, 0] + 1) % cfg.text_card
            _, after = masked_multistream_loss(logits, mask, changed)
            self.assertNotEqual(before["loss/assistant"].item(), after["loss/assistant"].item())
            loss.backward()
            for head in (model.text_linear, model.linears[0]):
                self.assertTrue(torch.isfinite(head.weight.grad).all())
                self.assertGreater(head.weight.grad.abs().sum().item(), 0)
            checkpoint = Path(directory) / "roundtrip.pt"
            torch.save(model.state_dict(), checkpoint)
            model.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)


if __name__ == "__main__":
    unittest.main()
