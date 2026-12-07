"""Prepare speaker-disjoint Kaldi inputs from the official SpeechOcean762 test split."""
import argparse
from pathlib import Path


def write_lines(path, lines):
    path.write_text(''.join(line + '\n' for line in lines), encoding='utf-8')


def entries(path):
    return [line.split() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'model', 'extractor', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('jobs', type=int)
    args = parser.parse_args()
    root = args.corpus.resolve()
    out = args.output.resolve()
    extractor = args.extractor.resolve()
    out.mkdir(parents=True, exist_ok=True)
    symbols = {phone: int(i) for phone, i in entries(args.model / 'phones.txt')}
    phones = {key: seq for key, *seq in entries(root / 'resource/text-phone')}
    words = {key: seq for key, *seq in entries(root / 'test/text')}
    waves = dict(entries(root / 'test/wav.scp'))
    speakers = entries(root / 'test/spk2utt')
    if not 1 <= args.jobs <= len(speakers):
        parser.error(f'jobs must be between 1 and {len(speakers)}')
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
