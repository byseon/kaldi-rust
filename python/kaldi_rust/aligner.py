"""Reusable monolingual forced alignment for services with a known transcript."""

from functools import lru_cache
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition


@lru_cache(maxsize=1)
def _recording_type():
    from kalpy.data import Segment

    class Recording(Segment):
        def __init__(self, samples):
            super().__init__('', end=len(samples) / 16000)
            self.samples = samples

        def load_audio(self):
            return self.samples

    return Recording


def _segment(samples):
    import numpy as np

    # The KalPy feature pipeline consumes Segment.wave and Segment.kaldi_wave.
    # Use a request-owned buffer, without writing a temporary recording.
    wave = np.asarray(samples)
    if wave.ndim != 1 or not wave.size:
        raise ValueError('expected nonempty mono audio at 16000 Hz')
    if wave.dtype == np.int16:
        wave = wave.astype(np.float32) / 32768
    elif wave.dtype.kind == 'f' and np.isfinite(wave).all() and np.max(np.abs(wave)) <= 1:
        wave = wave.astype(np.float32, copy=True)
    else:
        raise ValueError('expected int16 PCM or finite floating-point samples in [-1, 1]')

    return _recording_type()(wave)


class Aligner:
    """Load an acoustic model once and align independent recordings.

    Pass a path to an MFA model directory or archive. Each call uses fresh
    feature and graph state and exhaustive native Viterbi search.
    max_concurrency limits active recordings, acoustic_threads includes the
    calling thread. Use a context manager or close() when retiring the worker.
    """

    def __init__(self, model_path, *, language, dictionary=None, g2p_engine='mfa',
                 g2p_voice=None, max_concurrency=1, acoustic_threads=1, trim_cmvn=False):
        from .codeswitch import LanguageModel, _dictionary, _resolve_dictionary_path
        from .g2p import build_g2p_config

        if not isinstance(language, str) or not language:
            raise ValueError('expected a language tag')
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError('max_concurrency must be a positive integer')
        if type(acoustic_threads) is not int or not 1 <= acoustic_threads <= 32:
            raise ValueError('acoustic_threads must be an integer from 1 to 32')
        if not isinstance(trim_cmvn, bool):
            raise ValueError('trim_cmvn must be a boolean')
        self._limit = max_concurrency
        self._threads = acoustic_threads
        self._trim = trim_cmvn
        self._condition = Condition()
        self._active = 0
        self._closed = False
        self._path = Path(model_path).resolve()
        self._lang = language
        self._g2p = build_g2p_config(
            g2p_engines={language: g2p_engine},
            g2p_voices={language: g2p_voice} if g2p_voice is not None else None,
        )
        self._g2p.validate_for_tags([language])
        self._entries = {}
        if self._g2p.is_external(language):
            if dictionary is not None:
                raise ValueError('choose a dictionary or an external G2P engine')
        else:
            path = _resolve_dictionary_path(language, self._path, {language: dictionary})
            self._entries[language] = dict(_dictionary(path, None))
        self._staging = TemporaryDirectory()
        try:
            self._model = LanguageModel(self._path, Path(self._staging.name) / 'model')
        except BaseException:
            self._staging.cleanup()
            raise

    def align(self, audio, words):
        """Align a WAV path or mono 16 kHz samples to a sequence of words."""
        from .codeswitch import _align_recording, _validate

        if isinstance(words, (str, bytes)):
            raise ValueError('expected a sequence of words, not a transcript string')
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._active < self._limit)
            if self._closed:
                raise RuntimeError('aligner is closed')
            self._active += 1
        try:
            tokens = []
            for word in words:
                token = dict(word) if isinstance(word, dict) else {'word': word}
                if token.setdefault('lang', self._lang) != self._lang:
                    raise ValueError('use align_words for mixed languages')
                tokens.append(token)
            _validate(tokens)
            return _align_recording(
                audio if isinstance(audio, (str, PathLike)) else _segment(audio), tokens,
                language_models={self._lang: self._model}, entries=self._entries, g2p_config=self._g2p,
                model_paths={self._lang: self._path}, model_keys={self._lang: self._path},
                score_candidates=False, trim_cmvn=self._trim, acoustic_threads=self._threads,
            )
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def close(self):
        """Reject waiting callers and drain in-flight work before removing files."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._active == 0)
            self._model = None
            self._entries.clear()
            self._staging.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
