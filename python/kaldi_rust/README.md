# kaldi_rust

`__init__.py` exports the public Python surface, including `ChainGraph` and `ChainTdnn`. The command modules parse Kaldi-style options and archives and invoke the compiled `_native` extension. `chain_training.py` trains from GMM alignments. `chain_examples.py` and `chain_egs_training.py` read and train on unmerged Kaldi supervision examples. `chain_train_cli.py` implements the Kaldi-style CPU trainer entry points for supported models. See the [training commands](../../egs/mini_librispeech/chain/README.md).
