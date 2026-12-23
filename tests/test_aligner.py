"""Serving API tests without requiring optional model downloads."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import Mock

import pytest

from kaldi_rust import Aligner, aligner, codeswitch


def test_shared_model_independent_calls(monkeypatch, tmp_path):
    loaded = Mock(return_value=object())
    monkeypatch.setattr(codeswitch, 'LanguageModel', loaded)
    both = Barrier(2, timeout=5)

    def decode(path, words, **options):
        assert options['language_models']['fr'] is loaded.return_value
        assert options['g2p_config'].engine_for('fr') == 'espeak-ng'
        assert options['g2p_config'].voice_for('fr') == 'fr'
        assert options['score_candidates'] is False and options['trim_cmvn']
        assert options['acoustic_threads'] == 2
        assert options.get('span_cache') is None and options.get('phone_model_cache') is None
        both.wait()
        return words

    monkeypatch.setattr(codeswitch, '_align_recording', decode)
    with Aligner(tmp_path, language='fr', g2p_engine='espeak-ng', g2p_voice='fr',
                 max_concurrency=2, acoustic_threads=2, trim_cmvn=True) as model:
        loaded.assert_called_once()
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(model.align, tmp_path / 'a.wav', [w]) for w in ['un', 'deux']]
            assert [f.result(timeout=6) for f in calls] == [
                [{'lang': 'fr', 'word': 'un'}], [{'lang': 'fr', 'word': 'deux'}]]
        loaded.assert_called_once()
    with pytest.raises(RuntimeError, match='closed'):
        model.align('a.wav', ['un'])


def test_dictionary_loaded_once_and_slot_released_after_error(monkeypatch, tmp_path):
    monkeypatch.setattr(codeswitch, 'LanguageModel', Mock())
    path = tmp_path / 'ko.dict'
    path.write_text('가\tk a\n나\tn a\n', encoding='utf8')
    decode = Mock(side_effect=[ValueError('bad audio'), 'ok'])
    monkeypatch.setattr(codeswitch, '_align_recording', decode)
    with Aligner(tmp_path, language='ko', dictionary=path) as model:
        path.unlink()
        with pytest.raises(ValueError, match='bad audio'):
            model.align('bad.wav', ['가'])
        assert model._active == 0
        assert model.align('ok.wav', ['나']) == 'ok'
        assert decode.call_args.kwargs['entries']['ko']['나'] == {('n', 'a'): 1.0}


def test_close_drains_and_rejects_waiters(monkeypatch, tmp_path):
    started, release = Event(), Event()
    monkeypatch.setattr(codeswitch, 'LanguageModel', Mock())

    def decode(*args, **kwargs):
        started.set()
        assert release.wait(5)

    monkeypatch.setattr(codeswitch, '_align_recording', decode)
    model = Aligner(tmp_path, language='en', g2p_engine='g2p_en', max_concurrency=1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        active = pool.submit(model.align, 'a.wav', ['first'])
        try:
            assert started.wait(5)
            waiting = pool.submit(model.align, 'b.wav', ['next'])
            closing = pool.submit(model.close)
            with pytest.raises(RuntimeError, match='closed'):
                waiting.result(timeout=3)
            assert not closing.done()
        finally:
            release.set()
        active.result(timeout=5)
        closing.result(timeout=5)
    model.close()


def test_sample_ownership_and_validation(monkeypatch):
    np = pytest.importorskip('numpy')
    monkeypatch.setattr(aligner, '_recording_type', lambda: lambda wave: wave)
    samples = np.array([-32768, 0, 16384], dtype=np.int16)
    wave = aligner._segment(samples)
    assert wave.tolist() == [-1., 0., .5]
    assert not np.shares_memory(wave, aligner._segment(wave))
    for invalid in [[], [[0.]], [float('nan')], [1.01]]:
        with pytest.raises(ValueError):
            aligner._segment(invalid)


@pytest.mark.parametrize('kwargs', [
    {'max_concurrency': 0}, {'max_concurrency': True}, {'acoustic_threads': 33},
    {'g2p_engine': 'invalid'}, {'g2p_engine': 'espeak-ng', 'dictionary': 'a.dict'},
])
def test_invalid_options_before_loading(kwargs):
    with pytest.raises(ValueError):
        Aligner('missing', language='fr', **kwargs)


def test_aligner_rejects_mixed_tags_without_mutating_tokens(monkeypatch, tmp_path):
    monkeypatch.setattr(codeswitch, 'LanguageModel', Mock())
    decode = Mock()
    monkeypatch.setattr(codeswitch, '_align_recording', decode)
    token = {'word': 'read', 'pronunciations': ['R EH1 D']}
    with Aligner(tmp_path, language='en', g2p_engine='g2p_en') as model:
        model.align('a.wav', [token])
        assert 'lang' not in token
        assert decode.call_args.args[1] == [dict(token, lang='en')]
        with pytest.raises(ValueError, match='mixed languages'):
            model.align('a.wav', [dict(token, lang='fr')])
        with pytest.raises(ValueError, match='sequence'):
            model.align('a.wav', 'read')
    decode.assert_called_once()
