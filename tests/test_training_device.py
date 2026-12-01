import argparse
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from itertools import product
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from kaldi_rust import ChainTdnn, chain_egs_training, chain_train_cli, chain_training
from kaldi_rust.training_device import (
    _torch_matmul, add_device_arguments, configure_device, device_request,
)


class TestTrainingDevice(unittest.TestCase):
    def request(self, *flags, stacked=False):
        parser = argparse.ArgumentParser()
        add_device_arguments(parser)
        return device_request(parser, parser.parse_args(flags), stacked=stacked)

    def test_cpu_default_does_not_load_any_provider(self):
        with patch.dict(sys.modules, torch=None, numpy=None), redirect_stderr(StringIO()):
            for flags in ([], ["--use-gpu=no"]):
                net = Mock(spec=["_use_cpu"])
                self.assertEqual(configure_device(net, self.request(*flags)),
                                 {"backend": "Rust CPU LF-MMI TDNN", "device": "cpu"})
                net._use_cpu.assert_called_once_with()

    def test_cpu_selection_clears_a_previous_gpu_on_the_same_network(self):
        net = ChainTdnn(1, 2, 2, [0], 0)
        features = [[1.], [-2.]]
        scores = net.scores(features)
        callback = Mock(side_effect=RuntimeError("old provider called"))
        with patch.dict(sys.modules, torch=None, numpy=None), redirect_stderr(StringIO()):
            for flags in (["--use-gpu=no"], ["--use-gpu=optional", "--gpu-backend=torch"]):
                net._use_torch(callback)
                self.assertEqual(configure_device(net, self.request(*flags))["device"], "cpu")
                self.assertEqual(net.scores(features), scores)
        callback.assert_not_called()

    def test_stacked_cpu_selection_needs_no_device_methods(self):
        with redirect_stderr(StringIO()):
            for flags in ([], ["--use-gpu=optional"]):
                report = configure_device(object(), self.request(*flags, stacked=True), stacked=True)
                self.assertEqual(report["device"], "cpu")

    def test_missing_adapter_and_initialization_errors(self):
        net = Mock()
        net._use_wgpu.return_value = "Metal test adapter"
        with redirect_stderr(StringIO()) as log:
            self.assertEqual(configure_device(net, self.request("--use-gpu=yes"))["device"],
                             "Metal test adapter")
            net._use_wgpu.side_effect = LookupError("No hardware Metal or Vulkan adapter")
            with self.assertRaisesRegex(RuntimeError, "No hardware"):
                configure_device(net, self.request("--gpu-backend=wgpu"))
            self.assertEqual(configure_device(net, self.request("--use-gpu=optional"))["device"], "cpu")
            self.assertIn("Falling back to CPU", log.getvalue())
            net._use_wgpu.side_effect = RuntimeError("pipeline creation failed")
            with self.assertRaisesRegex(RuntimeError, "pipeline creation failed"):
                configure_device(net, self.request("--use-gpu=optional"))

    def test_torch_missing_dependency_and_unavailable_device(self):
        net = Mock()
        torch = Mock()
        torch.cuda.is_available.return_value = False
        torch.backends.mps.is_available.return_value = False
        for module, reason in [(None, "install kaldi-rust"), (torch, "no available")]:
            with self.subTest(reason=reason), patch.dict(sys.modules, torch=module, numpy=Mock()):
                with redirect_stderr(StringIO()) as log:
                    with self.assertRaisesRegex(RuntimeError, reason):
                        configure_device(net, self.request("--gpu-backend=torch"))
                    config = configure_device(net, self.request("--gpu-backend=torch", "--use-gpu=optional"))
                    self.assertEqual(config["device"], "cpu")
                    self.assertIn(reason, log.getvalue())
        net._use_torch.assert_not_called()

    def test_torch_selection(self):
        net, torch = Mock(), Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.current_device.return_value = 1
        torch.cuda.get_device_name.return_value = "test GPU"
        torch.backends.mps.is_available.return_value = True
        torch.backends.mps.get_name.return_value = "test Metal device"
        with patch.dict(sys.modules, torch=torch, numpy=Mock()), redirect_stderr(StringIO()):
            self.assertEqual(configure_device(net, self.request("--gpu-backend=torch"))["device"],
                             "cuda:1 (test GPU)")
            self.assertEqual(configure_device(net, self.request("--torch-device=mps"))["device"],
                             "mps (test Metal device)")
            self.assertTrue(callable(net._use_torch.call_args.args[0]))
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "no available cuda"):
                configure_device(net, self.request("--torch-device=cuda"))

    def test_rejected_options_precede_inputs_and_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "new" / "output")
            for main, args in [
                (chain_training.main, ["missing", out]),
                (chain_egs_training.main, [out, "egs", "--den-fst=missing"]),
                (chain_train_cli.train_main, ["missing", "den", "ark:missing", out]),
                (chain_train_cli.train2_main, ["missing", "den", "ark:missing", out]),
            ]:
                for flags in (["--use-gpu=no", "--gpu-backend=torch"],
                              ["--gpu-backend=wgpu", "--torch-device=cuda"],
                              ["--use-gpu=wait"]):
                    with self.subTest(main=main, flags=flags), redirect_stderr(StringIO()):
                        with self.assertRaises(SystemExit):
                            main(args + flags)
                        self.assertFalse(Path(out).parent.exists())
            with redirect_stderr(StringIO()) as log, self.assertRaises(SystemExit):
                chain_train_cli.train_main(["--optimizer=sgd", "--gpu-backend=torch", "x", "d", "e", out])
            self.assertIn("CPU-only", log.getvalue())

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "requires kaldi-rust[torch]")
    def test_torch_matrix_protocol_all_transposes(self):
        import numpy as np
        import torch

        # Use the Torch CPU kernel to test the byte protocol on GPU-less hosts.
        multiply = _torch_matmul(torch, np, "cpu")
        a = np.arange(6, dtype="<f4").reshape(2, 3)
        b = np.arange(12, dtype="<f4").reshape(3, 4)
        for transpose_a, transpose_b in product([False, True], repeat=2):
            left = a.T if transpose_a else a
            right = b.T if transpose_b else b
            result = multiply(left.tobytes("F"), *left.shape, transpose_a,
                              right.tobytes("F"), *right.shape, transpose_b)
            self.assertEqual(result, (a @ b).tobytes("F"))
