"""Bound completed payloads awaiting an ordered archive commit."""
from __future__ import annotations

import tempfile
from pathlib import Path

from .types import _Result


class PayloadBuffer:
    """Keep a byte-limited buffer; spill excess results to a private temp directory.

    Only the scheduler calls these methods. Workers keep their separate working
    set leases, and the committer loads at most one spilled payload at a time.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = max(0, int(max_bytes))
        self.retained_bytes = 0
        self.spilled_bytes = 0
        self._directory: tempfile.TemporaryDirectory | None = None
        self._serial = 0

    def retain(self, result: _Result) -> None:
        size = len(result.payload)
        if self.retained_bytes + size <= self.max_bytes:
            self.retained_bytes += size
            return
        if self._directory is None:
            self._directory = tempfile.TemporaryDirectory(prefix="pxcs-payloads-")
        path = Path(self._directory.name) / str(self._serial)
        self._serial += 1
        path.write_bytes(result.payload)
        result.payload_path = path
        result.payload = b""
        self.spilled_bytes += size

    def release_group(self, results: list[_Result | None]) -> None:
        self.retained_bytes -= sum(len(r.payload) for r in results if r is not None)

    def close(self) -> None:
        if self._directory is not None:
            self._directory.cleanup()
            self._directory = None


def take_payload(result: _Result) -> bytes:
    if result.payload_path is None:
        payload = result.payload
        result.payload = b""
        return payload
    path = result.payload_path
    payload = path.read_bytes()
    path.unlink()
    result.payload_path = None
    return payload
