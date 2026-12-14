"""Behavior and resource-lifetime regressions for the maintenance refactor."""
from __future__ import annotations

import hashlib
import os
import struct
import tempfile
import unittest
import weakref
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from pxc_core.image_io import ImageData, canonical_pixel_hash
from pxcs_core.archive import CreateOptions, create_archive, extract_archive, verify_archive
from pxcs_core import estimate, crypto
from pxcs_core.codec import encode_residual_with_preview, encode_zlib_residual
from pxcs_core.container import ArchiveReader
from pxcs_core.creation import commit, grouped
from pxcs_core.creation.payloads import PayloadBuffer, take_payload
from pxcs_core.creation.types import _GroupState, _Result
from pxcs_core.models import WorkItem
from pxcs_core.paths import SourceFile, collect_source_files
from tools import gen_golden


class PixelBufferTest(unittest.TestCase):
    def test_hash_matches_original_bytes_for_modes_and_noncontiguous_input(self):
        for mode, dtype, channels in [('RGB', 'u1', 3), ('I;16', '<u2', 1),
                                      ('I;16B', '>u2', 1), ('I', '<i4', 1), ('F', '<f4', 1)]:
            data = np.arange(6 * 8 * channels, dtype=np.dtype(dtype)).reshape(6, 8, channels)
            data = data[:, ::2, :]
            expected = hashlib.sha256(b'PXC-PIXELS\0' + mode.encode() +
                                      struct.pack('<II', 4, 6) + data.tobytes()).digest()
            self.assertEqual(canonical_pixel_hash(mode, 4, 6, data), expected)

    def test_lossless_preview_reuses_target_without_mutating_inputs(self):
        rng = np.random.default_rng(14)
        for mode, dtype in [('RGB', np.uint8), ('I;16', np.uint16)]:
            channels = 3 if mode == 'RGB' else 1
            a = rng.integers(0, 255, (32, 32, channels), dtype=dtype)
            b = np.bitwise_xor(a, 7)
            ref = ImageData(mode, 32, 32, a, pixel_hash=canonical_pixel_hash(mode, 32, 32, a))
            target = ImageData(mode, 32, 32, b, pixel_hash=canonical_pixel_hash(mode, 32, 32, b))
            before = (a.tobytes(), b.tobytes())
            payload, preview = encode_residual_with_preview(ref, target, 32, quant=0)
            self.assertTrue(payload)
            self.assertIs(preview, target)
            if dtype == np.uint8:
                _, preview = encode_zlib_residual(ref, target, quant=0)
                self.assertIs(preview, target)
            self.assertEqual(before, (a.tobytes(), b.tobytes()))

    def test_lossless_preview_fills_an_absent_input_hash(self):
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        b = np.ones_like(a)
        ref = ImageData('RGB', 8, 8, a)
        current = ImageData('RGB', 8, 8, b)
        expected = canonical_pixel_hash('RGB', 8, 8, b)
        for encode in [lambda: encode_residual_with_preview(ref, current, 8, quant=0),
                       lambda: encode_zlib_residual(ref, current, quant=0)]:
            _, preview = encode()
            self.assertEqual(preview.pixel_hash, expected)
            self.assertEqual(current.pixel_hash, b'')


class CreationLifetimeTest(unittest.TestCase):
    def test_aborted_create_cleans_spilled_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            for i in range(3):
                Image.new('RGB', (24, 24), (i, 20, 30)).save(src / f'{i}.png')
            buffers = []
            def failing_buffer(_limit):
                buf = PayloadBuffer(0)
                buffers.append(buf)
                retain = buf.retain
                def spill_then_fail(result):
                    retain(result)
                    raise OSError('injected failure after spill')
                buf.retain = spill_then_fail
                return buf
            with mock.patch.object(grouped, 'PayloadBuffer', side_effect=failing_buffer):
                with self.assertRaisesRegex(OSError, 'after spill'):
                    create_archive(root / 'out.pxcs', [str(src)], CreateOptions(
                        quiet=True, progress=False, residual_codec='zlib'))
            self.assertGreater(buffers[0].spilled_bytes, 0)
            self.assertIsNone(buffers[0]._directory)
            self.assertFalse((root / 'out.pxcs').exists())

    def test_streamed_file_duplicate_keeps_complete_stats_and_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            with (src / 'a.bin').open('wb') as fh:
                for _ in range(64):
                    fh.write(b'x' * (1 << 20))
            os.link(src / 'a.bin', src / 'b.bin')
            out = root / 'out.pxcs'
            stats = create_archive(out, [str(src)], CreateOptions(quiet=True, progress=False))
            self.assertEqual((stats.files, stats.dups, stats.skipped), (2, 1, 0))
            with ArchiveReader(out) as reader:
                self.assertEqual(len(reader.entries), 2)
                self.assertEqual(reader.entries[1].codec, 'dup')
            self.assertEqual(verify_archive(out, level='source').failed, 0)

    def test_old_layer_pixels_are_collectable_before_group_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'image.png'
            path.write_bytes(b'stat only')
            item = WorkItem(SourceFile(path, path.name), ('test',))
            image = ImageData('RGB', 8, 8, np.zeros((8, 8, 3), dtype=np.uint8))
            weak_image = weakref.ref(image)
            result = _Result(item, image=image)
            future = Future()
            future.set_result(result)
            state = _GroupState(('test',), [item, item, item], results=[None] * 3,
                                depths=[0, 1, 2], layers=[[], [], []], layer_pos=2)
            creator = grouped.GroupedCreator(Path(tmp) / 'out.pxcs', [], CreateOptions())
            creator.detail_done = creator.tasks_done = creator.tasks_bytes = 0
            creator.update_progress = mock.Mock()
            creator.payloads = PayloadBuffer(1024)
            creator.collect_future(future, state, 1)
            del image
            self.assertIsNone(result.image)
            self.assertIsNotNone(weak_image())
            creator.submit_next_layer(state)
            self.assertIsNone(weak_image(), 'completed results retained obsolete parent pixels')
            creator.payloads.close()

    def test_disabled_cross_refs_do_not_decode_key_thumbnails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            Image.new('RGB', (24, 24), 'blue').save(src / 'single.png')
            with mock.patch.object(commit, '_file_thumbnail', side_effect=AssertionError('extra decode')):
                stats = create_archive(root / 'out.pxcs', [str(src)],
                                       CreateOptions(quiet=True, progress=False))
            self.assertEqual(stats.images, 1)

    def test_spilled_payloads_roundtrip_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            rng = np.random.default_rng(15)
            original = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
            for i in range(3):
                data = original.copy()
                data[:i * 3 + 1, :12] = i
                Image.fromarray(data).save(src / f'{i}.png')
            buffers = []
            def force_spill(_limit):
                buf = PayloadBuffer(0)
                buffers.append(buf)
                return buf
            archive = root / 'out.pxcs'
            with mock.patch.object(grouped, 'PayloadBuffer', side_effect=force_spill):
                stats = create_archive(archive, [str(src)], CreateOptions(
                    quiet=True, progress=False, threads=2, residual_codec='zlib'))
            self.assertEqual(stats.skipped, 0)
            self.assertGreater(buffers[0].spilled_bytes, 0)
            self.assertIsNone(buffers[0]._directory)
            self.assertEqual(verify_archive(archive).failed, 0)
            restored = root / 'restored'
            self.assertEqual(extract_archive(archive, restored, quiet=True).failed, 0)
            for f in src.iterdir():
                np.testing.assert_array_equal(np.asarray(Image.open(f)),
                                              np.asarray(Image.open(restored / f.name)))

    def test_buffer_accounting_and_cleanup_of_unused_spills(self):
        item = WorkItem(SourceFile(Path('unused'), 'unused'), ())
        buffer = PayloadBuffer(3)
        first = _Result(item, payload=b'abc')
        second = _Result(item, payload=b'defg')
        buffer.retain(first)
        buffer.retain(second)
        spilled = second.payload_path
        self.assertEqual(buffer.retained_bytes, 3)
        self.assertTrue(spilled.is_file())
        self.assertEqual(take_payload(second), b'defg')
        self.assertFalse(spilled.exists())
        buffer.release_group([first, second])
        self.assertEqual(buffer.retained_bytes, 0)
        self.assertEqual(take_payload(first), b'abc')
        self.assertEqual(first.payload, b'')
        buffer.retain(_Result(item, payload=b'oversize'))
        directory = Path(buffer._directory.name)
        buffer.close()
        self.assertFalse(directory.exists())


class EstimateSemanticsTest(unittest.TestCase):
    def test_preserves_filenames_folders_and_regex_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            for folder in ['one', 'two']:
                (src / folder).mkdir(parents=True)
                for i in range(2):
                    Image.new('RGB', (24, 24), (i, 20, 40)).save(src / folder / f'123_p{i}.png')
            expected = sorted(f'{d}/123_p{i}.png' for d in ['one', 'two'] for i in range(2))
            seen = []
            real = estimate.create_archive
            def capture(out, inputs, options):
                seen.extend(sorted(f.rel for f in collect_source_files(inputs)))
                return real(out, inputs, options)
            with mock.patch.object(estimate, 'create_archive', side_effect=capture):
                stats = estimate.estimate_archive(root / 'x.pxcs', [str(src)], CreateOptions(
                    quiet=True, progress=False, group_mode='regex', group_regex=r'(123)_p',
                    key_ref_scope='folder'))
            self.assertEqual(seen, expected)
            self.assertEqual(stats.sampled_files, 4)

    def test_sample_caps_hold_for_one_large_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            for i in range(12):
                Image.new('RGB', (24, 24), (i, 20, 40)).save(src / f'{i}.png')
            stats = estimate.estimate_archive(root / 'x.pxcs', [str(src)],
                CreateOptions(quiet=True, progress=False), sample_files=3, sample_bytes=256)
            self.assertLessEqual(stats.sampled_files, 3)
            self.assertLessEqual(stats.sampled_bytes, 256)

    def test_aggregate_estimate_weights_bytes_and_container_overhead(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            (src / 'large.txt').write_bytes(b'abcdefgh' * 100_000)
            for i in range(9):
                (src / f'{i}.txt').write_bytes(bytes(range(50 + i)))
            stats = estimate.estimate_archive(root / 'estimate.pxcs', [str(src)],
                                             CreateOptions(quiet=True, progress=False))
            actual = root / 'actual.pxcs'
            create_archive(actual, [str(src)], CreateOptions(quiet=True, progress=False))
            self.assertLess(abs(stats.estimated_bytes - actual.stat().st_size), 32)
            self.assertLessEqual(stats.estimated_low, stats.estimated_bytes)
            self.assertGreaterEqual(stats.estimated_high, stats.estimated_bytes)


class GoldenEnvironmentTest(unittest.TestCase):
    def test_different_zlib_still_checks_decoded_pixels(self):
        case = gen_golden._build_cases()[0]
        other_layout = dict(case, tile_size=16)
        alternate = gen_golden._encode(other_layout)
        with mock.patch.object(gen_golden, '_build_cases', return_value=[case]), \
             mock.patch.object(gen_golden, '_encode', return_value=alternate), \
             mock.patch.object(gen_golden.zlib, 'ZLIB_RUNTIME_VERSION', 'different'):
            self.assertEqual(gen_golden._check_vectors(), 0)
        changed = dict(other_layout, data=other_layout['data'].copy())
        changed['data'][0, 0, 0] ^= 1
        altered = gen_golden._encode(changed)
        with mock.patch.object(gen_golden, '_build_cases', return_value=[case]), \
             mock.patch.object(gen_golden, '_encode', return_value=altered), \
             mock.patch.object(gen_golden.zlib, 'ZLIB_RUNTIME_VERSION', 'different'):
            self.assertEqual(gen_golden._check_vectors(), 1)


class ReaderReuseTest(unittest.TestCase):
    @unittest.skipUnless(crypto._argon2id_available(), 'Argon2id unavailable')
    def test_encrypted_extract_and_verify_each_derive_key_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            (src / 'notes.txt').write_bytes(b'test contents' * 100)
            archive = root / 'encrypted.pxcs'
            create_archive(archive, [str(src)], CreateOptions(
                quiet=True, progress=False, password='pw', kdf='argon2id',
                kdf_memory_kib=8192, kdf_iterations=1, kdf_lanes=1))
            for level in ['metadata', 'quick', 'full', 'source']:
                with mock.patch.object(crypto, 'derive_key', wraps=crypto.derive_key) as derive:
                    result = verify_archive(archive, password='pw', level=level)
                    self.assertEqual(result.failed, 0)
                    self.assertEqual(derive.call_count, 1)
            with mock.patch.object(crypto, 'derive_key', wraps=crypto.derive_key) as derive:
                result = extract_archive(archive, root / 'restored', password='pw', quiet=True)
                self.assertEqual(result.failed, 0)
                self.assertEqual(derive.call_count, 1)
            self.assertEqual((root / 'restored/notes.txt').read_bytes(), (src / 'notes.txt').read_bytes())

    def test_full_raw_verification_reads_payload_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'src'
            src.mkdir()
            Image.new('RGB', (24, 24), 'blue').save(src / 'a.jpg')
            archive = root / 'raw.pxcs'
            create_archive(archive, [str(src)], CreateOptions(
                quiet=True, progress=False, jpegxl=False))
            real = ArchiveReader
            read = real.read_entry_data
            calls = []
            def counted(reader, entry):
                calls.append(entry.id)
                return read(reader, entry)
            with mock.patch.object(real, 'read_entry_data', new=counted):
                self.assertEqual(verify_archive(archive, threads=1).failed, 0)
            self.assertEqual(calls, [0])


if __name__ == '__main__':
    unittest.main()
