# mini LibriSpeech

The [full CPU chain2 recipe](chain2/README.md) trains the six-layer TDNN from the original GMM baseline, speed-perturbed features, online i-vectors and alternate-pronunciation lattices. It builds the pronunciation-weighted `tgsmall` word graph and scores the development set.

The basic training driver prepares the official mini LibriSpeech splits, builds language resources, computes MFCCs, and trains and aligns a monophone model with the Rust wheel. It then trains the [CPU chain TDNN](chain/README.md) using the 500 shortest training recordings. The source checkout supplies Kaldi's original shell, Perl and Python recipe scripts.

Activate the environment containing the built wheel. Install Bash, Perl, FLAC, gzip, the Unix text utilities used by the recipe and either curl or wget for an empty download cache. Allow several GiB for language graphs and intermediates. Run the driver from the kaldi-rust root.

```sh
git clone https://github.com/kaldi-asr/kaldi.git kaldi-source
git -C kaldi-source checkout e02e35f0254bb033fab73d1df99fc34123e31d56
./egs/mini_librispeech/run.sh "$PWD/kaldi-source" "$PWD/corpus" "$PWD/exp/mini"
```

Use a new work directory. The download cache can be shared across runs. Set `PYTHON` to an absolute wheel-environment interpreter when running outside an activated environment. The model and training metrics are written to `exp/mini/exp/chain_tdnn/final.raw` and `result.json`. Arguments after the work directory pass through to the trainer. The data/content terms are listed in the [license guide](../../docs/licensing.md). The [benchmark](../../docs/mini-librispeech.md) includes reproduction commands for the original GMM recipe through stage 8 and the separate native stage-9 reference.
