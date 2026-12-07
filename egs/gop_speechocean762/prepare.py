"""Prepare speaker-disjoint Kaldi inputs from an official SpeechOcean762 split."""
import argparse
from pathlib import Path


def write_lines(path, lines):
    path.write_text(''.join(line + '\n' for line in lines), encoding='utf-8')


def entries(path):
    return [line.split() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def validate_output(out, split, waves, jobs):
    if out.exists() and not out.is_dir():
        raise ValueError(f'output path is not a directory: {out}')
    marker = out / 'split'
    if marker.exists():
        existing = marker.read_text(encoding='utf-8').strip()
        if existing != split:
            raise ValueError(f'output directory {out} belongs to split {existing!r}, refusing to overwrite with {split!r}')
    elif out.exists() and any(out.iterdir()):
        shard_wavs = [d / 'wav.scp' for d in out.iterdir() if d.is_dir() and d.name.isdigit() and (d / 'wav.scp').exists()]
        if not shard_wavs:
            raise ValueError(f'output directory {out} is non-empty without a split marker')
        existing_utts = {row[0] for p in shard_wavs for row in entries(p)}
        if existing_utts != set(waves):
            raise ValueError(f'output directory {out} contains shards from a different split than {split!r}')
    if out.exists():
        extra = sorted(d.name for d in out.iterdir() if d.is_dir() and d.name.isdigit() and int(d.name) >= jobs)
        if extra:
            raise ValueError(f'output directory {out} has extra shard directories {extra} for jobs={jobs}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'model', 'extractor', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('jobs', type=int)
    parser.add_argument('--split', choices=('train', 'test'), default='test')
    args = parser.parse_args()
    root = args.corpus.resolve()
    out = args.output.resolve()
    extractor = args.extractor.resolve()
    split_dir = root / args.split
    symbols = {phone: int(i) for phone, i in entries(args.model / 'phones.txt')}
    phones = {key: seq for key, *seq in entries(root / 'resource/text-phone')}
    words = {key: seq for key, *seq in entries(split_dir / 'text')}
    waves = dict(entries(split_dir / 'wav.scp'))
    speakers = entries(split_dir / 'spk2utt')
    if not 1 <= args.jobs <= len(speakers):
        parser.error(f'jobs must be between 1 and {len(speakers)}')
    try:
        validate_output(out, args.split, waves, args.jobs)
    except ValueError as exc:
        parser.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    write_lines(out / 'split', [args.split])
    vocab = {w: str(i) for i, w in enumerate(sorted({w for seq in words.values() for w in seq}), 1)}
    for i in range(args.jobs):
        folder = out / str(i)
        folder.mkdir(exist_ok=True)
        group = speakers[i::args.jobs]
        keys = sorted(k for _, *utterances in group for k in utterances)
        write_lines(folder / 'words', (' '.join([k, *(vocab[w] for w in words[k])]) for k in keys))
        word_keys = (f'{k}.{j}' for k in keys for j in range(len(words[k])))
        write_lines(folder / 'word-phones', (' '.join([k, *(str(symbols[t]) for t in phones[k])]) for k in word_keys))
        write_lines(folder / 'wav.scp', (f'{k} {root / waves[k]}' for k in keys))
        write_lines(folder / 'spk2utt', (' '.join(row) for row in group))
    write_lines(out / 'disambig', (str(i) for name, i in symbols.items() if name.startswith('#')))
    write_lines(out / 'splice.conf', (extractor / 'splice_opts').read_text().split())
    write_lines(out / 'ivec.conf', [
        f'--cmvn-config={extractor}/online_cmvn.conf', '--ivector-period=10',
        f'--splice-config={out}/splice.conf', f'--lda-matrix={extractor}/final.mat',
        f'--global-cmvn-stats={extractor}/global_cmvn.stats', f'--diag-ubm={extractor}/final.dubm',
        f'--ivector-extractor={extractor}/final.ie', '--num-gselect=5', '--min-post=0.025',
        '--posterior-scale=0.1', '--max-count=0',
    ])


if __name__ == '__main__':
    main()
