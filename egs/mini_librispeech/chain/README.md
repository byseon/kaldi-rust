# Chain TDNN training

This directory trains a time-delay neural network with lattice-free maximum mutual information (LF-MMI). The basic recipe uses a three-frame splice, a 64-unit affine/ReLU hidden layer and a linear output per acoustic pdf. Rust implements network evaluation, weighted forward–backward on the graphs, gradient updates, initialization and raw-model persistence. Python reads the archives and schedules utterances. One SGD step uses the mean objective of one utterance.

## Selecting a device

CPU is the default. The prebuilt Apple Silicon wheel supports GPU matrix multiplication in the basic spliced affine/ReLU/affine network. The aligned-data trainer, unmerged-example trainer, and Kaldi-style minibatch trainers use the same device options. Explicitly selecting a backend requires an available hardware GPU. With `--use-gpu=optional`, the training log reports when the trainer falls back to CPU. [Installation and hardware choices](../../../README.md#train-a-chain-tdnn-on-cpu-or-gpu)

```sh
kaldi-rust-train-chain /path/to/s5 exp/wgpu --gpu-backend wgpu --limit 8 --epochs 2
kaldi-rust-train-chain /path/to/s5 exp/torch --gpu-backend torch --limit 8 --epochs 2
```

Native wgpu selects a hardware Metal or Vulkan adapter. PyTorch selects CUDA when available, then MPS. Choose explicitly with `--torch-device cuda` or `--torch-device mps`. Both backends use float32 matrix products for network forward propagation and gradients. Graph forward–backward, frame weights, clipping, and application of parameter updates run on CPU. Models use the same Kaldi raw format on all devices. The stacked-network `--optimizer=sgd` implementation uses CPU.

On an Apple M4 Pro, the two commands above each processed 8,675 frames per epoch from the same eight recordings. Both finished at −0.92805229 LF-MMI per frame after reloading the raw model, within 1e-9 of the CPU run. Both also trained from unmerged examples and with the two Kaldi-style minibatch commands. MFA loaded each GPU-trained model with its matching monophone archive and produced the same five word intervals and 14 phone intervals on the walkthrough recording. Hardware verification covered native Metal and PyTorch MPS. CUDA and Vulkan need separate hardware checks.

## From GMM alignments

Use a prepared `s5` directory from the [full driver](../README.md) or an existing compatible Kaldi experiment. Input paths below are relative to `s5`.

| Inputs | Use |
| --- | --- |
| `data/train_500short/{feats.scp,cmvn.scp,utt2spk}` | Input features and speaker mean/variance normalization |
| `exp/mono/{tree,final.mdl,ali.*.gz}` | Phone context, transition-to-pdf mapping, forced frame alignments and phone strings |

```sh
./egs/mini_librispeech/chain/run.sh /path/to/s5 exp/basic-chain
kaldi-rust-train-chain /path/to/s5 exp/short-check --limit 8 --epochs 2
```

Use `--data-dir` and `--alignment-dir` together for another aligned split. For the full five hours of monophone-aligned training data use `--data-dir data/train_clean_5 --alignment-dir exp/mono_ali_train_clean_5`. The trainer checks feature/alignment lengths. Its default numerator fixes one pdf per frame and includes the corresponding graph normalization probability. The denominator combines a phone bigram estimated from the selected training alignments with the transition model and tree. The default frame subsampling factor is one and the default leaky-HMM coefficient is zero. New experiments get their own output directories.

The artifacts include `phone_lm.fst`, `den.fst`, `normalization.fst`, `initial.raw`, `final.raw` and `result.json`. The initial and reloaded final objectives both evaluate the same examples with fixed parameters. Higher LF-MMI values indicate improvement on these examples. The epoch logs measure the objective while parameters are changing. A raw nnet3 network supplies pdf scores. Decoding and forced alignment additionally require appropriate feature processing, transition information and search or supervision graphs.

## From Kaldi chain examples

To use a normalized multi-path numerator, supply binary unmerged single-sequence archives written by `nnet3-chain-get-egs` and their matching denominator FST. These archives already contain the features, output time indexes, numerator and derivative weights. Pass archives in training order.

```sh
kaldi-rust-train-chain-egs exp/from-egs cegs.1.ark cegs.2.ark --den-fst den.fst --epochs 2
```

This entry point supports one contiguous acoustic input named `input`, one chain output and sufficient context for every output center. It preserves the output stride and frame weights. It uses a single spliced affine/ReLU/affine architecture. The official mini LibriSpeech stage 9 additionally needs its own network components, i-vector input, preparation and minibatch training commands. See the [recipe catalog](../../../docs/recipes.md) for command coverage and [CPU checks](../../../docs/mini-librispeech.md) for measured results.


## Kaldi command entry points

The wheel implements `chain-est-phone-lm` (including n-gram backoff pruning), `chain-make-den-fst`, `nnet3-chain-train` and `nnet3-chain-train2` for the supported CPU configuration. With a prepared upstream raw network and merged example table, the train2 command reads the same binary inputs as native Kaldi. The directory must contain `default.den.fst` for an `output-default` network.

```sh
nnet3-chain-train2 --use-gpu=no --xent-regularize=0 before.raw ./den-dir ark:merged.ark after.raw
```

The raw reader/writer supports the affine/ReLU/affine topology in text and binary, including pretrained weights, biases, node names and component learning rates. The raw writer resets ReLU diagnostic counters. The basic recipe works end to end with the wheel. Reproducing the original stage-9 network, multi-input pipeline and its full set of nnet3 commands remains a separate milestone.
