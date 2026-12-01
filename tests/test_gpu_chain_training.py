"""Compare real GPU updates with the CPU trainer on the same Kaldi raw model."""

import math
import os
import unittest

from kaldi_rust import ChainGraph, ChainTdnn


class GpuChainTrainingTest(unittest.TestCase):
    def compare_updates(self, configure):
        cpu = ChainTdnn(3, 13, 5, [-1, 0, 1], 19)
        initial = cpu.to_bytes(True)
        cpu = ChainTdnn.from_bytes(initial)
        gpu = ChainTdnn.from_bytes(initial)
        configure(gpu)
        den = ChainGraph(1, 5, [(0, 0, i, 0.) for i in range(5)], [0.], [0.])
        x = [[math.sin(0.5 * i + j) for j in range(3)] for i in range(23)]
        labels = [i % 5 for i in range(len(x))]
        for _ in range(2):
            self.assertAlmostEqual(cpu.train_aligned(x, labels, den, 0.05),
                                   gpu.train_aligned(x, labels, den, 0.05), delta=2e-5)
        rows = [1, 4, 7, 10, 13, 16, 19]
        num = ChainGraph.linear(5, [labels[i] for i in rows] * 2)
        args = ([x, x[::-1]], num, den, [rows, rows], [[1., 0.5, 0., 1., 0., 1., 0.25]] * 2,
                0.75, 0.002, 0.01, 0.001)
        self.assertAlmostEqual(cpu.train_minibatch(*args), gpu.train_minibatch(*args), delta=2e-5)
        raw = gpu.to_bytes(True)
        self.assertNotEqual(initial, raw)
        scores = ChainTdnn.from_bytes(raw).scores(x)
        error = max(abs(a - b) for u, v in zip(cpu.scores(x), scores) for a, b in zip(u, v))
        self.assertLess(error, 2e-5)

    @unittest.skipUnless(os.getenv("KALDI_RUST_TEST_WGPU"), "requires a hardware wgpu adapter")
    def test_wgpu_hardware_updates(self):
        self.compare_updates(lambda net: net._use_wgpu())

    @unittest.skipUnless(os.getenv("KALDI_RUST_TEST_TORCH_GPU"), "requires PyTorch CUDA or MPS")
    def test_torch_hardware_updates(self):
        from kaldi_rust.training_device import DeviceRequest, configure_device

        self.compare_updates(lambda net: configure_device(net, DeviceRequest("yes", "torch", None)))
