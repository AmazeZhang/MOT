"""Lossless conversion for NumPy scalar values at the blind-ledger write boundary."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np


def _native_scalar(value):
    if isinstance(value, (np.bool_, np.integer, np.floating)):
        native = value.item()
        if isinstance(native, (bool, int, float)):
            return native
    raise TypeError(f"Unsupported blind-ledger JSON value: {type(value).__name__}")


def dump(payload, handle, **kwargs):
    json.dump(payload, handle, default=_native_scalar, **kwargs)


def configure_ledger_encoding(engine):
    # s47r_engine uses json only to write the blind ledger. Leave the tracker and
    # shared json module untouched, including all predicate types during tracking.
    engine.json = SimpleNamespace(dump=dump)
