# SPDX-License-Identifier: Apache-2.0
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
_PATH = Path(__file__).resolve().parents[1] / "egs/gop_speechocean762/mix_reference.py"
_SPEC = importlib.util.spec_from_file_location("mix_reference", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_reference_mask_typical_fallback_and_strict() -> None:
    phone = np.array(["AA", "AA", "AA", "B", "B", "B", "C", "C"])
    total = np.array([9.0, 10.0, 8.0, 9.0, 7.0, 8.0, 6.0, 8.0])
    acc = np.array([2.0, 1.5, 2.0, 1.5, 2.0, 1.5, 2.0, 1.0])
    data = {"phone": phone, "utterance_total": total, "human_accuracy": acc}
    got = _MOD.reference_mask(data)
    strict = _MOD.reference_mask(data, strict=True)
    no_acc = _MOD.reference_mask({"phone": phone, "utterance_total": total})
    assert got.dtype == np.bool_
    assert got.tolist() == [True, True, False, True, True, False, True, False]
    assert strict.tolist() == [True, True, False, True, False, False, False, False]
    assert no_acc.tolist() == strict.tolist()
    assert total.tolist() == [9.0, 10.0, 8.0, 9.0, 7.0, 8.0, 6.0, 8.0]


def test_reference_mask_malformed_label_shape() -> None:
    bad = {"phone": np.array([["AA", "B"]]), "utterance_total": np.array([[9.0, 10.0]])}
    with pytest.raises(ValueError):
        _MOD.reference_mask(bad)
