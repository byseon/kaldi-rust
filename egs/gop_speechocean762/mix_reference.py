# SPDX-License-Identifier: Apache-2.0
"""Reference sample selection mask for SpeechOcean762 GOP scoring."""

from collections.abc import Mapping

import numpy as np


def _numeric_vector(values: object, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != shape or arr.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must be a 1D numeric array matching phone shape")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def reference_mask(data: Mapping[str, object], *, strict: bool = False) -> np.ndarray:
    """Return bool mask of reference samples (utterance_total>=9, sparse fallback)."""
    phone = np.asarray(data["phone"])
    if phone.ndim != 1 or phone.dtype.kind != "U":
        raise ValueError("phone must be a 1D unicode array")
    total = _numeric_vector(data["utterance_total"], phone.shape, "utterance_total")
    base = total >= 9
    if strict or "human_accuracy" not in data:
        return base
    acc = _numeric_vector(data["human_accuracy"], phone.shape, "human_accuracy")
    phones, counts = np.unique(phone[base], return_counts=True)
    covered = phones[counts >= 2]
    return base | (~np.isin(phone, covered) & (acc == 2))
