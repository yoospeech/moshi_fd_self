"""Offline loader checks without installing torch or downloading weights."""

import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from full_duplex.alignment import COHERE_REPOSITORY, load_cohere


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.hub = ModuleType('huggingface_hub')
        self.hub.snapshot_download = Mock()
        self.transformers = ModuleType('transformers')
        self.transformers.AutoProcessor = Mock()
        self.transformers.AutoModelForSpeechSeq2Seq = Mock()
        self.modules = patch.dict('sys.modules', {
            'huggingface_hub': self.hub, 'transformers': self.transformers,
        })
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_local_model_is_loaded_and_frozen(self):
        with tempfile.TemporaryDirectory() as root:
            processor, model = load_cohere(root, device='cuda:1')
        self.hub.snapshot_download.assert_not_called()
        model.to.assert_called_once_with('cuda:1')
        model.eval.assert_called_once_with()
        model.requires_grad_.assert_called_once_with(False)

    def test_model_id_is_passed_to_transformers(self):
        load_cohere()
        self.transformers.AutoProcessor.from_pretrained.assert_called_once_with(COHERE_REPOSITORY)
        self.transformers.AutoModelForSpeechSeq2Seq.from_pretrained.assert_called_once_with(COHERE_REPOSITORY)

    def test_download_failure_is_reported(self):
        self.transformers.AutoProcessor.from_pretrained.side_effect = RuntimeError('network unavailable')
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, 'network unavailable'):
                load_cohere(root)


if __name__ == '__main__':
    unittest.main()
