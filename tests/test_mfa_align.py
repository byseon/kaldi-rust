import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave
import zipfile

from kaldi_rust import _native
from kaldi_rust.mfa_align import align_one
from kaldi_rust.mfa_model import pack_mini_mono


def make_model(folder):
    symbols = ['<eps>']
    for base in ('SIL', 'SPN', 'AA', 'B'):
        if base in ('SIL', 'SPN'):
            symbols.append(base)
        symbols.extend(f'{base}_{position}' for position in ('B', 'E', 'I', 'S'))
    phone_ids = ' '.join(str(i) for i in range(1, len(symbols)))
    topo = f'''<Topology> <TopologyEntry> <ForPhones> {phone_ids} </ForPhones>
<State> 0 <PdfClass> 0 <Transition> 0 0.5 <Transition> 1 0.5 </State>
<State> 1 </State> </TopologyEntry> </Topology>'''
    model, tree = _native.initialize_mono(topo, 39, binary=True)
    (folder / 'final.mdl').write_bytes(model)
    (folder / 'tree').write_bytes(tree)
    (folder / 'phones.txt').write_text(''.join(f'{p} {i}\n' for i, p in enumerate(symbols)))
    return len(symbols) - 1


class ModelExportTest(unittest.TestCase):
    def test_preserves_binary_and_symbol_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            make_model(folder)
            archive = folder / 'model.zip'
            pack_mini_mono(folder, archive)
            with zipfile.ZipFile(archive) as z:
                for name in ('final.mdl', 'tree', 'phones.txt'):
                    self.assertEqual(z.read(name), (folder / name).read_bytes())
                self.assertEqual(json.loads(z.read('meta.json'))['phones'], ['AA', 'B'])
            original = archive.read_bytes()
            (folder / 'phones.txt').write_text('<eps> 0\nSIL 1\nSPN 2\n')
            with self.assertRaisesRegex(ValueError, 'inventories disagree'):
                pack_mini_mono(folder, archive)
            self.assertEqual(archive.read_bytes(), original)


@unittest.skipUnless(all(importlib.util.find_spec(package) for package in (
    'montreal_forced_aligner', 'kalpy', '_kalpy', 'pynini', 'pgvector',
)), 'requires MFA and its Kalpy/Pynini runtime')
class MfaAlignmentTest(unittest.TestCase):
    def test_rust_graph_preserves_weighted_paths_and_oov_word_id(self):
        import pynini
        from kalpy.decoder.training_graphs import TrainingGraphCompiler
        from montreal_forced_aligner.models import AcousticModel
        from kaldi_rust.mfa_graph import RustTrainingGraphCompiler

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            make_model(folder)
            archive = folder / 'model.zip'
            pack_mini_mono(folder, archive)
            model = AcousticModel(archive, root_directory=folder / 'models')
            lexicon = model.lexicon_compiler
            dictionary = folder / 'words.dict'
            dictionary.write_text('one\t0.8\tAA\none\t0.2\tB AA\ntwo\tB\n')
            lexicon.load_pronunciations(dictionary)
            lexicon.create_fsts()
            args = model.model_path, model.tree_path, lexicon
            compilers = [cls(*args, transition_scale=0.7, self_loop_scale=0.1)
                         for cls in (TrainingGraphCompiler, RustTrainingGraphCompiler)]
            graphs = [pynini.Fst.read_from_string(
                compiler.compile_fst('two missing one').write_to_string()
            ) for compiler in compilers]
            inputs = [g.copy().project('input').rmepsilon().optimize() for g in graphs]
            self.assertTrue(pynini.equivalent(*inputs, delta=0.001))
            output = pynini.arcmap(graphs[1], map_type='rmweight').project('output').rmepsilon().optimize()
            expected = pynini.accep('two <unk> one', token_type=lexicon.word_table)
            self.assertTrue(pynini.equivalent(output, expected))
            with self.assertRaisesRegex(ValueError, 'fixed transcript'):
                compilers[1].compile_fst('one', interjection_words=['two'])

    @patch('kalpy.decoder.training_graphs._TrainingGraphCompiler',
           side_effect=AssertionError("single-file alignment invoked the Kalpy graph compiler"))
    def test_mfa_graph_and_textgrid_with_gmm_and_chain(self, native_compiler):
        from praatio import textgrid

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pdfs = make_model(folder)
            archive = folder / 'model.zip'
            pack_mini_mono(folder, archive)
            recording = folder / 'example.wav'
            samples = [int(10000 * math.sin(i * 0.1)) for i in range(6400)]
            with wave.open(str(recording), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(struct.pack(f'<{len(samples)}h', *samples))
            transcript = folder / 'example.lab'
            transcript.write_text('One two.')
            dictionary = folder / 'example.dict'
            dictionary.write_text('one\tAA\ntwo\tB\n')
            network = folder / 'final.raw'
            _native.ChainTdnn(13, 8, pdfs, [-1, 0, 1], 3).save(network)
            grid = folder / 'result.TextGrid'
            for raw_model in (None, network):
                with self.subTest(chain=raw_model is not None):
                    ctm = align_one(recording, transcript, dictionary, archive, grid,
                                    chain_model=raw_model)
                    tiers = textgrid.openTextgrid(str(grid), includeEmptyIntervals=False)
                    words = [i.label for i in tiers.getTier('words').entries if i.label != '<eps>']
                    self.assertEqual(words, ['one', 'two'])
                    self.assertTrue(math.isfinite(ctm.likelihood))
                    self.assertAlmostEqual(tiers.maxTimestamp, 0.4)
                    for name in ('phones', 'words'):
                        entries = tiers.getTier(name).entries
                        self.assertTrue(all(i.end > i.start for i in entries))
                        self.assertTrue(all(a.end <= b.start for a, b in zip(entries, entries[1:])))
            _native.ChainTdnn(13, 8, pdfs + 1, [0], 3).save(network)
            with self.assertRaisesRegex(ValueError, 'output dimension'):
                align_one(recording, transcript, dictionary, archive, grid, chain_model=network)
            native_compiler.assert_not_called()


if __name__ == '__main__':
    unittest.main()
