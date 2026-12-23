"""English span pronunciations for the english_us_arpa acoustic inventory."""
from functools import lru_cache
from itertools import groupby
import re
import unicodedata


@lru_cache(maxsize=1)
def _backend():
    from g2p_en import G2p
    return G2p()


def _phones(symbols, word):
    phones = []
    for symbol in symbols:
        if symbol == ' ' or symbol in {'.', ',', '?', '!', '-', "'"}:
            continue
        if not re.fullmatch(r'[A-Z]+[012]?', symbol):
            raise ValueError(f'unsupported g2p_en symbol {symbol!r} for {word!r}')
        phones.append(symbol)
    if not phones:
        raise ValueError(f'g2p_en produced no phones for {word!r}')
    return tuple(phones)


def _group_count(word):
    """Count backend tokens for a source word without phonemizing it in isolation."""
    if re.fullmatch(r"[a-zA-Z]+", word):
        return 1
    from g2p_en.expand import normalize_numbers
    from g2p_en.g2p import word_tokenize

    # Mirror g2p_en 2.1 text cleanup only for boundary accounting.
    text = unicodedata.normalize('NFD', normalize_numbers(word)).lower()
    text = re.sub(r"[^ a-z'.,?!-]", '', text)
    text = text.replace('i.e.', 'that is').replace('e.g.', 'for example')
    return len(word_tokenize(text))


def predict_span(lang, ordered_words, *, voice=None):
    """Keep POS context across words and return one stressed ARPAbet tuple per token."""
    if lang.lower().replace('-', '_') not in {'en', 'en_us', 'english', 'english_us_arpa'}:
        raise ValueError(f'[{lang}] g2p_en supports English with the english_us_arpa model')
    if voice is not None:
        raise ValueError('g2p_en does not support voice overrides')
    if not ordered_words:
        return []
    try:
        g2p = _backend()
        output = g2p(' '.join(ordered_words))
        groups = [list(group) for lexical, group in groupby(output, lambda p: p != ' ') if lexical]
        counts = [_group_count(word) for word in ordered_words]
        if not all(counts) or sum(counts) != len(groups):
            raise ValueError('cannot reconcile g2p_en output with source word boundaries')
        result = []
        offset = 0
        for word, count in zip(ordered_words, counts):
            symbols = (p for group in groups[offset:offset + count] for p in group)
            result.append(_phones(symbols, word))
            offset += count
        return result
    except LookupError as exc:
        raise RuntimeError(
            'g2p_en needs NLTK data. Run python -m nltk.downloader cmudict '
            'averaged_perceptron_tagger averaged_perceptron_tagger_eng'
        ) from exc


def homograph_variants(words, predictions):
    """Keep the span prediction first and only expand known g2p_en homographs."""
    homographs = _backend().homograph2features
    variants = []
    for word, primary in zip(words, predictions, strict=True):
        entry = homographs.get(word.lower().strip(".,?!"))
        if entry is None:
            variants.append((primary,))
            continue
        first, second, _pos = entry
        choices = (primary, _phones(first, word), _phones(second, word))
        variants.append(tuple(dict.fromkeys(choices)))
    return variants
