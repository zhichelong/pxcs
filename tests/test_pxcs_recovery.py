"""Recover one block per stripe and refuse to publish unverified repairs."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from tools import pxcs_recovery


class RecoveryTests(unittest.TestCase):
    def test_corruption_and_truncated_tail_in_separate_stripes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original.pxcs"
            block = pxcs_recovery._BLOCK
            original.write_bytes(bytes(range(251)) * ((9 * block) // 251) + b"end")
            expected = sha256(original.read_bytes()).digest()
            sidecar = root / "data.pxfix"
            pxcs_recovery.protect(original, sidecar)
            with original.open("r+b") as stream:
                stream.seek(500)
                stream.write(b"corrupt")
                stream.truncate(original.stat().st_size - 19)
            damaged = original.read_bytes()
            output = root / "fixed.pxcs"
            self.assertEqual(pxcs_recovery.repair(original, sidecar, output), 2)
            self.assertEqual(sha256(output.read_bytes()).digest(), expected)
            self.assertEqual(original.read_bytes(), damaged)
            with self.assertRaises(FileExistsError):
                pxcs_recovery.repair(original, sidecar, output)

    def test_multiple_bad_blocks_in_one_stripe_leave_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "original.pxcs"
            original.write_bytes(b"a" * (pxcs_recovery._BLOCK * 2))
            sidecar = root / "data.pxfix"
            pxcs_recovery.protect(original, sidecar)
            with original.open("r+b") as stream:
                stream.write(b"b")
                stream.seek(pxcs_recovery._BLOCK)
                stream.write(b"b")
            output = root / "fixed.pxcs"
            with self.assertRaises(ValueError):
                pxcs_recovery.repair(original, sidecar, output)
            self.assertFalse(output.exists())
