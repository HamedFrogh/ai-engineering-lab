"""A durable, partitioned, append-only log (the shape of a Kafka topic) on local disk.

Each partition is a JSON-lines file. A record's offset is its line number. Readers keep their own
offsets, so a consumer can restart from any committed position and read exactly the same records.
"""

from __future__ import annotations

import json
import os
import zlib
from pathlib import Path


def partition_for(key: str, partitions: int) -> int:
    return zlib.crc32(key.encode()) % partitions


class Log:
    def __init__(self, root: str | Path, partitions: int | None = None):
        self.root = Path(root)
        meta = self.root / "meta.json"
        if meta.exists():
            self.partitions = json.loads(meta.read_text())["partitions"]
        else:
            if partitions is None:
                raise FileNotFoundError(f"no log at {self.root}")
            self.root.mkdir(parents=True, exist_ok=True)
            self.partitions = partitions
            for p in range(partitions):
                (self.root / f"partition-{p}.jsonl").touch()
            meta.write_text(json.dumps({"partitions": partitions}))
        self._lines: list[list[str]] = [[] for _ in range(self.partitions)]
        self._pos = [0] * self.partitions

    def _path(self, p: int) -> Path:
        return self.root / f"partition-{p}.jsonl"

    def append(self, p: int, records: list[dict]) -> int:
        """Append records ({"arrival": ms, "value": payload}) durably. Returns the first new offset."""
        first = self.size(p)
        with open(self._path(p), "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return first

    def _refresh(self, p: int) -> None:
        with open(self._path(p), encoding="utf-8") as f:
            f.seek(self._pos[p])
            chunk = f.read()
        if not chunk:
            return
        complete = chunk.rfind("\n") + 1  # ignore a torn final line until it is complete
        self._lines[p].extend(chunk[:complete].splitlines())
        self._pos[p] += len(chunk[:complete].encode("utf-8"))

    def size(self, p: int) -> int:
        self._refresh(p)
        return len(self._lines[p])

    def read(self, p: int, offset: int, n: int) -> list[dict]:
        if offset + n > len(self._lines[p]):
            self._refresh(p)
        return [json.loads(line) for line in self._lines[p][offset : offset + n]]
