"""Small crash-tolerant JSONL helpers used by LIBERO evaluation."""

import json
import os
from pathlib import Path


def append_jsonl(path: str, record: dict) -> None:
    if not path:
        return
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(record) + "\n").encode("utf-8")
    # A killed process may leave a truncated final JSON object without a
    # newline. Seal it before appending so the next row remains parseable.
    with open(output, "ab+") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size:
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.seek(0, os.SEEK_END)
                handle.write(b"\n")
        handle.seek(0, os.SEEK_END)
        handle.write(encoded)
