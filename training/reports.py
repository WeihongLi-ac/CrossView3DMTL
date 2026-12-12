"""Atomic numeric reports: reject nonfinite/unsupported values before replacement."""

import json, os
from pathlib import Path
import numpy as np


def write_json(path, value):
    def scalar(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError("Unsupported report value: " + type(obj).__name__)

    text = json.dumps(value, default=scalar, allow_nan=False, indent=2) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    os.replace(partial, path)
