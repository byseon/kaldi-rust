# Align a reading prompt and an ASR transcript

Use `kaldi-rust-align-transcripts` when a prompt and an ASR hypothesis describe the same recording. Each text gets its own word and phone intervals on the WAV time axis. The ASR system supplies its hypothesis and model identifier.

```mermaid
flowchart LR
    A["Single audio recording"] --> R["Forced alignment: reference"]
    A --> H["Forced alignment: hypothesis"]
    M["Manifest row: utterance_id, audio, optional language"] --> R
    M --> H
    REF["reference: text + source provenance"] --> S1["Split optional [en] / [ko] spans"]
    ASR["External ASR adapter -> hypothesis: text + source provenance"] --> S2["Split optional [en] / [ko] spans"]
    S1 --> R
    S2 --> H
    RES["Configured en / ko models and dictionaries"] --> R
    RES --> H
    R --> O["OUTPUT_DIR: independent word & phone alignments + provenance"]
    H --> O
```

## Try it with a recording

Save one JSON object per line in `recordings.jsonl`. This example deliberately changes one word. Audio paths are relative to the manifest. Supply either transcript or both. For a monolingual recording set `"language": "en"`. For a mixed recording prefix each language span with a tag in **each** transcript.

```json
{"utterance_id":"demo","audio":"demo.wav","reference":{"source":"reading-prompt","text":"[ko] 다음 단어는 [en] ship"},"hypothesis":{"source":"example-asr","text":"[ko] 다음 단어는 [en] sheep"}}
```

Install the MFA-enabled wheel built from this revision. The local wheel verification used CPython 3.12 on Apple Silicon macOS. Supply the absolute path to that wheel and the MFA model and dictionary files.

```sh
uv init --bare --python 3.12 align-demo
cd align-demo
uv python pin 3.12
# Resolve the platform-specific local wheel for this project.
cat >> pyproject.toml <<'TOML'

[tool.uv]
environments = ["sys_platform == 'darwin' and platform_machine == 'arm64' and python_version == '3.12'"]
TOML
uv add --no-sync "kaldi-rust[mfa,g2p-korean] @ file://${MFA_WHEEL}"
uv sync
uv run kaldi-rust-align-transcripts ../recordings.jsonl results \
  --model "en=$EN_MODEL" --dict "en=$EN_DICT" \
  --model "ko=$KO_MODEL" --dict "ko=$KO_DICT"
```

Open `results/demo.json` and compare the word and phone boundaries under `alignments.reference` and `alignments.hypothesis`. Each keeps its input text and source. A target-only recording uses just the `reference` field.

[Alignment and model setup](../README.md) · [Blind pronunciation-error benchmark](../egs/gop_speechocean762/BLIND.md)
