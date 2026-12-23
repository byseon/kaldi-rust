"""English span pronunciations for the english_us_arpa acoustic inventory."""
from functools import lru_cache
from itertools import groupby
import re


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
        # Digits and punctuation can expand or disappear during tokenization.
        # Avoid a silent shift even when multiple changes cancel in the total count.
        if all(re.fullmatch(r"[A-Za-z]+(?:'[A-Za-z]+)?", word) for word in ordered_words):
            output = g2p(' '.join(ordered_words))
            groups = [list(group) for lexical, group in groupby(output, lambda p: p != ' ') if lexical]
            if len(groups) == len(ordered_words):
                return [_phones(group, word) for word, group in zip(ordered_words, groups)]
        return [_phones(g2p(word), word) for word in ordered_words]
    except LookupError as exc:
        raise RuntimeError(
            'g2p_en needs NLTK data. Run python -m nltk.downloader cmudict '
            'averaged_perceptron_tagger averaged_perceptron_tagger_eng'
        ) from exc
