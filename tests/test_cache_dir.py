"""LUT_BITNET_CACHE_DIR: writable cache root for read-only model directories."""
import os

import pytest

from lut_bitnet._model import cache_dir_for, cache_root, lm_head_int8_path, resolve_model_dir


def _model_dir(tmp_path):
    d = tmp_path / 'model'
    d.mkdir()
    return d


def test_cache_paths_follow_env(tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    cache = tmp_path / 'cache'
    monkeypatch.setenv('LUT_BITNET_CACHE_DIR', str(cache))
    assert cache_root(str(model_dir)) == str(cache)
    assert cache_dir_for(str(model_dir), 'decode', False) == str(cache / 'lut_codes' / 'decode_full')
    assert cache_dir_for(str(model_dir), 'prefill', True) == str(cache / 'lut_codes' / 'prefill_comp')
    assert lm_head_int8_path(str(model_dir)) == str(cache / 'lm_head_int8.bin')


def test_cache_paths_default_to_model_dir(tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    monkeypatch.delenv('LUT_BITNET_CACHE_DIR', raising=False)
    assert cache_dir_for(str(model_dir), 'decode', False) == str(
        model_dir / 'lut_codes' / 'decode_full')
    assert lm_head_int8_path(str(model_dir)) == str(model_dir / 'lm_head_int8.bin')


def test_cache_paths_empty_env_falls_back(tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    monkeypatch.setenv('LUT_BITNET_CACHE_DIR', '')
    assert cache_root(str(model_dir)) == os.path.abspath(str(model_dir))
    assert lm_head_int8_path(str(model_dir)) == os.path.join(
        os.path.abspath(str(model_dir)), 'lm_head_int8.bin')


def test_cache_root_env_is_absolutized(tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('LUT_BITNET_CACHE_DIR', 'rel_cache')
    assert cache_root(str(model_dir)) == os.path.abspath(str(tmp_path / 'rel_cache'))


def test_resolve_model_dir_without_lut_codes(tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    (model_dir / 'tokenizer.json').write_text('')
    (model_dir / 'model.safetensors').write_text('')
    monkeypatch.delenv('LUT_BITNET_MODEL_DIR', raising=False)
    assert resolve_model_dir(str(model_dir)) == os.path.abspath(str(model_dir))


def test_resolve_model_dir_error_mentions_cache_dir(tmp_path):
    with pytest.raises(FileNotFoundError, match='LUT_BITNET_CACHE_DIR'):
        resolve_model_dir(str(tmp_path))
