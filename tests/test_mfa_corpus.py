"""Exercise both corpus workers in stock MFA's actual workflow."""
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

from kaldi_rust import _native
from kaldi_rust.mfa_align import align_one
from kaldi_rust.mfa_model import pack_mini_mono
from test_mfa_align import make_model


@unittest.skipUnless(all(importlib.util.find_spec(p) for p in (
    'montreal_forced_aligner', '_kalpy', 'pynini', 'pgvector',
)), 'requires MFA and its native runtime')
class MfaCorpusTest(unittest.TestCase):
    def test_two_utterances_share_source_audio_cmvn_and_separate_model_caches(self):
        from praatio import textgrid

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / 'corpus'
            speaker = corpus / 'one-speaker'
            speaker.mkdir(parents=True)
            pdfs = make_model(root)
            model = root / 'mono.zip'
            pack_mini_mono(root, model)
            dictionary = root / 'two.dict'
            dictionary.write_text('one\tAA\ntwo\tB\n')
            network = root / 'chain.raw'
            _native.ChainTdnn(13, 8, pdfs, [-1, 0, 1], 17).save(network)

            # Deliberately different spectra/durations make per-recording CMVN, indices,
            # or feeding the GMM's 39 final coefficients detectable by the reference below.
            acc = _native._CmvnAccumulator()
            expected = {}
            for name, size, frequency, text in (
                ('first', 12800, 120, 'one two'), ('second', 19200, 520, 'two one'),
            ):
                recording = speaker / (name + '.wav')
                samples = [int(11000 * math.sin(2*math.pi*frequency*i/16000)
                               + 9000 * math.sin(i*i*0.00001)) for i in range(size)]
                with wave.open(str(recording), 'wb') as audio:
                    audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    audio.writeframes(struct.pack(f'<{size}h', *samples))
                recording.with_suffix('.lab').write_text(text)
                frames = _native.compute_mfcc(samples, 16000)
                acc.accumulate(_native._encode_feature_matrix(frames, False, False, 1))
                expected[name] = (size / 16000, len(frames), text.split())
            stats = root / 'speaker.cmvn'
            _native.write_matrix(stats, acc.stats(), double_precision=True)

            env = dict(os.environ, MFA_ROOT_DIR=str(root / 'mfa-home'))
            cache = root / 'shared-work'
            bin_dir = Path(sys.executable).parent
            for engine, cmd in (
                ('stock', [bin_dir / 'mfa', 'align']),
                ('gmm', [bin_dir / 'kaldi-rust-mfa-corpus-align']),
                ('chain', [bin_dir / 'kaldi-rust-mfa-corpus-align', '--chain-model', network]),
            ):
                proc = subprocess.run(
                    [*cmd, corpus, dictionary, model, root/engine, '-t', cache, '--no_clean',
                     '--num_jobs', '1', '--overwrite', '--acoustic_scale', '0.1'],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=120,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout[-3000:])

            # A stock completion or cached GMM result cannot satisfy the chain check.
            digest = hashlib.sha256(network.read_bytes()).hexdigest()
            for backend, subfolder in [('GMM', 'rust-graphs-gmm'), ('chain', 'rust-graphs-chain-' + digest)]:
                work = cache / 'kaldi-rust' / subfolder
                graph_log = next(work.rglob('compile_train_graphs.1.log')).read_text()
                self.assertIn('Compiled 2 fixed-transcript graphs with Rust', graph_log)
                log = next(work.rglob('align.1.log')).read_text()
                for _, frames, _ in expected.values():
                    self.assertRegex(log, rf'Rust {backend} aligned \S+ \({frames} frames\)')

            def grid(folder, name):
                return textgrid.openTextgrid(str(next(folder.rglob(name+'.TextGrid'))),
                                             includeEmptyIntervals=False)

            for name, (duration, _, words) in expected.items():
                recording = speaker / (name + '.wav')
                ref = root / 'reference' / (name + '.TextGrid')
                align_one(recording, recording.with_suffix('.lab'), dictionary, model, ref,
                          chain_model=network, cmvn_stats=stats, acoustic_scale=0.1)
                chain = grid(root/'chain', name)
                reference = grid(ref.parent, name)
                self.assertAlmostEqual(chain.maxTimestamp, duration)
                entries = chain.getTier('words').entries
                self.assertEqual([e.label for e in entries], words)
                self.assertEqual(list(entries), [e for e in reference.getTier('words').entries
                                                if e.label != '<eps>'])
                self.assertTrue(all(0 <= e.start < e.end <= duration for e in entries))
                stock = grid(root/'stock', name)
                gmm = grid(root/'gmm', name)
                for tier in ('words', 'phones'):
                    self.assertEqual(stock.getTier(tier).entries, gmm.getTier(tier).entries)
