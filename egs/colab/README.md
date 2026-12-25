# Interactive word alignment

The setup cell installs `kaldi-rust[mfa]==0.1.0a10` with uv in a dedicated Python 3.12 environment. The notebook uses `rust-mfa align-one` for a single recording.

The CPU notebook aligns the recording “Where is my brother now?” with its transcript, plots the word intervals on the waveform and lets you listen to each word separately. It also exports a Praat TextGrid with word and phone tiers. [Open in Colab](https://colab.research.google.com/github/byseon/kaldi-rust/blob/main/egs/colab/word_alignment.ipynb) · [Recording attribution](audio/README.md)
