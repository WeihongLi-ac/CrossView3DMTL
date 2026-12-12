"""Write scalar training logs and per-validation metric tables."""

import json
import time
from pathlib import Path


class ScalarLog:
    def __init__(self, path):
        self.path = Path(path)

    def write(self, metrics, step):
        timestamp = time.time()
        with self.path.open("a") as stream:
            for name, value in metrics.items():
                record = {
                    "time": timestamp,
                    "step": step,
                    "name": name,
                    "value": float(value),
                }
                stream.write(json.dumps(record, allow_nan=False) + "\n")


def append_validation(directory, filename, metrics, step):
    with (Path(directory) / filename).open("a") as stream:
        stream.write(f"step: {step:06d}\n")
        stream.write("".join(f"| {key:>20} " for key in metrics) + "\n")
        stream.write(
            "".join(f"| {value:20.4f} " for value in metrics.values()) + "\n\n"
        )
