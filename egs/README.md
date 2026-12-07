# Speech recipes

Start with [mini LibriSpeech](mini_librispeech/README.md) to train a CPU TDNN with the Rust wheel. The full driver prepares speech and alignments. Its [chain subdirectory](mini_librispeech/chain/README.md) also accepts a prepared Kaldi data directory.

For other corpora, consult the [upstream recipe catalog](../docs/recipes.md). It lists the pinned recipe versions, conventional and alternate entry points, runtime requirements and verified backends.

Use [SpeechOcean762](gop_speechocean762/README.md) to compare two pronunciation metrics with human English phone ratings and check Rust against the native Kaldi scoring command.
