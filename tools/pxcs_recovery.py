"""Build and apply optional block repair files. Requires only Python's stdlib.

Each repair file covers one physical file (.pxcs or one volume). The original
must have been healthy when the repair file was created. A stripe repairs one
bad or missing block if the parity block and all other data blocks are intact.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
import struct
import tempfile


_MAGIC = b"PXCSFIX1"
_BLOCK = 1 << 20
_STRIPE = 8
_DIGEST = sha256().digest_size
_HEADER = struct.Struct("<8sQ")


@contextmanager
def _new_file(destination: Path):
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
            path = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        # Publish only a complete file. Linking refuses to overwrite a path
        # created by another process between the start and end of repair.
        os.link(path, destination)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _stripes(size):
    for start in range(0, size, _BLOCK * _STRIPE):
        end = min(size, start + _BLOCK * _STRIPE)
        yield [(offset, min(_BLOCK, size - offset)) for offset in range(start, end, _BLOCK)]


def _exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("unexpected end of repair file or archive")
    return data


def protect(archive: Path, sidecar: Path) -> int:
    """Create parity and hashes for the archive bytes, without changing them."""
    with archive.open("rb") as original, _new_file(sidecar) as repair:
        size = os.fstat(original.fileno()).st_size
        if size <= 0:
            raise ValueError("archive must be nonempty")
        header = _HEADER.pack(_MAGIC, size)
        repair.write(header)
        whole = sha256(header)
        for stripe in _stripes(size):
            parity = 0
            for _, length in stripe:
                block = _exact(original, length)
                whole.update(block)
                repair.write(sha256(block).digest())
                parity ^= int.from_bytes(block, "little")
            parity_bytes = parity.to_bytes(_BLOCK, "little")
            repair.write(sha256(parity_bytes).digest())
            repair.write(parity_bytes)
        if original.read(1):
            raise ValueError("archive size changed during protection")
        repair.write(whole.digest())
    return size


def repair(archive: Path, sidecar: Path, output: Path) -> int:
    """Write a new verified copy, returning the number of repaired blocks."""
    with archive.open("rb") as damaged, sidecar.open("rb") as recovery:
        header = _exact(recovery, _HEADER.size)
        magic, size = _HEADER.unpack(header)
        blocks = (size + _BLOCK - 1) // _BLOCK
        stripes = (blocks + _STRIPE - 1) // _STRIPE
        expected_size = _HEADER.size + (blocks + 1) * _DIGEST + stripes * (_DIGEST + _BLOCK)
        if magic != _MAGIC or not size or expected_size != os.fstat(recovery.fileno()).st_size:
            raise ValueError("invalid repair file header or size")
        if os.fstat(damaged.fileno()).st_size > size:
            raise ValueError("archive is larger than the file recorded in the repair data")
        count = 0
        whole = sha256(header)
        with _new_file(output) as restored:
            for number, stripe in enumerate(_stripes(size), 1):
                hashes = [_exact(recovery, _DIGEST) for _ in stripe]
                parity_hash = _exact(recovery, _DIGEST)
                parity_bytes = _exact(recovery, _BLOCK)
                blocks_read = [damaged.read(length) for _, length in stripe]
                broken = [i for i, (block, expected) in enumerate(zip(blocks_read, hashes))
                          if len(block) != stripe[i][1] or sha256(block).digest() != expected]
                if broken:
                    if len(broken) != 1 or sha256(parity_bytes).digest() != parity_hash:
                        raise ValueError(f"stripe {number} exceeds repair capacity")
                    missing = broken[0]
                    corrected = int.from_bytes(parity_bytes, "little")
                    for i, block in enumerate(blocks_read):
                        if i != missing:
                            corrected ^= int.from_bytes(block, "little")
                    block = corrected.to_bytes(_BLOCK, "little")[:stripe[missing][1]]
                    if sha256(block).digest() != hashes[missing]:
                        raise ValueError(f"stripe {number} reconstructed block hash mismatch")
                    blocks_read[missing] = block
                    count += 1
                for block in blocks_read:
                    restored.write(block)
                    whole.update(block)
            if whole.digest() != _exact(recovery, _DIGEST):
                raise ValueError("repaired archive failed the whole-file hash check")
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("protect", help="save repair data for a known-good archive")
    restore = commands.add_parser("repair", help="create a new copy using saved repair data")
    for command in (create, restore):
        command.add_argument("archive", type=Path)
        command.add_argument("sidecar", type=Path)
    restore.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "protect":
            size = protect(args.archive, args.sidecar)
            print(f"Protected {size} bytes: {args.sidecar}")
        else:
            count = repair(args.archive, args.sidecar, args.output)
            print(f"Verified {args.output}; repaired {count} blocks")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
