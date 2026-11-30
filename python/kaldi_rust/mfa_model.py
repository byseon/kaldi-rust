"""Package a mini LibriSpeech MFCC+deltas monophone model for stock MFA."""
import argparse
import json
from pathlib import Path
import tempfile
import zipfile

from . import _native


def pack_mini_mono(model_dir, output):
    """Preserve the model's binary parameters, tree and original phone ID mapping."""
    source = Path(model_dir)
    model = (source / 'final.mdl').read_bytes()
    tree = (source / 'tree').read_bytes()
    phone_table = (source / 'phones.txt').read_bytes()
    phones, pdfs, _, _, dimension, _ = _native._AlignmentModel(model, 1., 1.).info()
    if _native.tree_info(tree) != (pdfs, 1, 0) or dimension != 39:
        raise ValueError('expected a matching monophone tree and 39-dimensional MFCC+deltas GMM')
    labels = dict(line.split() for line in phone_table.decode().splitlines() if line.strip())
    if labels.get('<eps>') != '0' or not {'SIL', 'SPN'} <= labels.keys():
        raise ValueError('expected the mini LibriSpeech SIL/SPN phone table')
    modeled = {p for p in labels if p != '<eps>' and not p.startswith('#')}
    if len(modeled) != phones or {int(labels[p]) for p in modeled} != set(range(1, phones + 1)):
        raise ValueError('phone table and transition model inventories disagree')
    nonsilence = {p.rsplit('_', 1)[0] for p in modeled} - {'SIL', 'SPN'}
    for phone in nonsilence | {'SIL', 'SPN'}:
        if any(phone + '_' + suffix not in labels for suffix in ('B', 'E', 'I', 'S')):
            raise ValueError('expected all four position-dependent variants for ' + phone)
    meta = {
        'version': '3.4.4', 'architecture': 'gmm-hmm', 'phone_type': 'monophone',
        'language': 'unknown', 'phone_set_type': 'ARPA', 'phones': sorted(nonsilence),
        'optional_silence_phone': 'SIL', 'oov_phone': 'SPN', 'position_dependent_phones': True,
        'features': {
            'sample_frequency': 16000, 'frame_length': 25, 'frame_shift': 10,
            'low_frequency': 20, 'high_frequency': 0, 'snip_edges': True,
            'use_energy': False, 'dither': 1, 'uses_deltas': True,
            'uses_cmvn': True, 'uses_speaker_adaptation': False,
        },
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        archive = Path(staging) / 'model.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for name, data in (('final.mdl', model), ('tree', tree), ('phones.txt', phone_table),
                               ('meta.json', json.dumps(meta, indent=2))):
                z.writestr(name, data)
        archive.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path, help='mini LibriSpeech exp/mono with phones.txt')
    parser.add_argument('output', type=Path, help='output MFA acoustic model zip')
    args = parser.parse_args(argv)
    try:
        pack_mini_mono(args.model_dir, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')


if __name__ == '__main__':
    main()
