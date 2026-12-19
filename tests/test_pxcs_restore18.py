"""Regressions for default extraction, coverage, and JPEG XL keyframe fallback."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms

import pxcs
from pxc_core.image_io import load_image
from pxcs_core import jxl
from pxcs_core.archive import CreateOptions, create_archive, extract_archive, verify_archive
from pxcs_core.container import ArchiveReader, PxcsFormatError
from pxcs_core.creation import encoding


class Restore18Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.src = self.root / "src"
        self.src.mkdir()

    def archive(self, **kwargs):
        output = self.root / "test.pxcs"
        options = CreateOptions(threads=1, quiet=True, **kwargs)
        stats = create_archive(output, [str(self.src)], options)
        self.assertEqual(stats.skipped, 0)
        return output, stats

    def jpeg_pair(self):
        base = np.random.default_rng(8).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        variant = base.copy()
        variant[:8, :8] = 16
        for name, data in [("a.jpg", base), ("b.jpg", variant)]:
            Image.fromarray(data).save(self.src / name, quality=97, subsampling=0)

    def test_auto_original_pixels_and_explicit_reencode(self):
        self.jpeg_pair()
        archive, _ = self.archive(jpegxl=False, delta_quant=0)
        out = self.root / "auto"
        stats = extract_archive(archive, out, quiet=True)
        self.assertEqual((stats.originals, stats.pixels, stats.reencoded), (1, 1, 0))
        self.assertEqual((out / "a.jpg").read_bytes(), (self.src / "a.jpg").read_bytes())
        self.assertEqual(load_image(out / "b.png").pixel_hash, load_image(self.src / "b.jpg").pixel_hash)
        original = self.root / "strict"
        with self.assertRaises(PxcsFormatError):
            extract_archive(archive, original, restore="original", quiet=True)
        self.assertFalse(original.exists())
        explicit = self.root / "reencode"
        stats = extract_archive(archive, explicit, restore="reencode", quiet=True)
        self.assertEqual(stats.reencoded, 2)
        self.assertTrue((explicit / "b.jpg").is_file())
        legacy = self.root / "legacy"
        stats = extract_archive(archive, legacy, restore="legacy", quiet=True)
        self.assertEqual((stats.originals, stats.reencoded), (1, 1))
        with self.assertRaises(PxcsFormatError):
            extract_archive(archive, self.root / "conflict", lossless=True, quality=95)

    def test_default_conversion_is_part_of_collision_planning(self):
        self.jpeg_pair()
        Image.new("RGB", (12, 12), "red").save(self.src / "b.png")
        Image.new("RGB", (12, 12), "blue").save(self.src / "b (2).png")
        archive, _ = self.archive(jpegxl=False, delta_quant=0)
        with self.assertRaises(PxcsFormatError):
            extract_archive(archive, self.root / "conflict", quiet=True)
        out = self.root / "renamed"
        stats = extract_archive(archive, out, quiet=True, on_conflict="rename")
        self.assertEqual(stats.extracted, 4)
        self.assertTrue((out / "b (3).png").is_file())

    def test_source_reports_original_bytes_and_pixels_per_entry(self):
        self.jpeg_pair()
        archive, _ = self.archive(jpegxl=False, delta_quant=0)
        with redirect_stdout(io.StringIO()) as stdout:
            stats = verify_archive(archive, level="source", as_json=True)
        report = json.loads(stdout.getvalue())
        self.assertTrue(report["structure_verified"])
        entries = {entry["path"]: entry for entry in report["entries"]}
        self.assertEqual(entries["a.jpg"]["original"], "passed")
        self.assertEqual(entries["b.jpg"]["original"], "unavailable")
        self.assertEqual(entries["b.jpg"]["pixels"], "passed")
        self.assertEqual(stats.failed, 0)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pxcs.main(["verify", str(archive), "--level", "source", "--json"]), 3)

    def test_duplicate_stats_and_source_coverage_include_logical_names(self):
        self.jpeg_pair()
        (self.src / "b.jpg").write_bytes((self.src / "a.jpg").read_bytes())
        for name in ("a.txt", "b.txt"):
            (self.src / name).write_text("same text", encoding="utf-8")
        archive, stats = self.archive(jpegxl=False)
        self.assertEqual((stats.dups, stats.image_dups, stats.file_dups), (2, 1, 1))
        with redirect_stdout(io.StringIO()):
            verified = verify_archive(archive, level="source", as_json=True)
        self.assertEqual(verified.coverage["original"]["passed"], 4)

    def test_jpeg_exact_overrides_quant_candidates_but_preserves_pixels(self):
        self.jpeg_pair()
        archive, stats = self.archive(jpegxl=False, jpeg_pixel_lossless=True, quant_list=(24,))
        self.assertEqual(stats.lossy_deltas, 0)
        with ArchiveReader(archive) as reader:
            self.assertTrue(all(not entry.quant for entry in reader.entries))
            self.assertTrue(any(entry.codec.endswith("_residual") for entry in reader.entries))
        out = self.root / "restored"
        self.assertEqual(extract_archive(archive, out, quiet=True).extracted, 2)
        for original in self.src.glob("*.jpg"):
            actual = out / original.name
            if not actual.exists():
                actual = actual.with_suffix(".png")
            self.assertEqual(load_image(actual).pixel_hash, load_image(original).pixel_hash)

    def test_png_outside_webp_size_uses_pixel_jxl_and_retains_metadata(self):
        if not jxl.available():
            self.skipTest("imagecodecs JPEG XL is unavailable")
        source = self.src / "oversize.png"
        width, height = 16400, 24
        data = np.tile(np.arange(width, dtype=np.uint8)[None, :, None], (height, 1, 4))
        data[..., -1] = 255
        data[0, 0, -1] = 64
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        Image.fromarray(data).save(source, compress_level=0, icc_profile=profile)
        with patch.object(encoding, "encode_webp_lossless") as webp:
            archive, stats = self.archive()
        webp.assert_not_called()
        self.assertEqual(stats.keyframes, 1)
        with ArchiveReader(archive) as reader:
            self.assertEqual(reader.header.version_minor, 7)
            self.assertEqual(reader.entries[0].codec, "jxl_lossless")
        out = self.root / "restored"
        self.assertEqual(extract_archive(archive, out, quiet=True).extracted, 1)
        restored = load_image(out / source.name)
        np.testing.assert_array_equal(restored.data, data)
        self.assertEqual(restored.icc_profile, profile)

    def test_png_webp_failure_keeps_original_when_jxl_disabled_or_unavailable(self):
        source = self.src / "source.png"
        Image.new("RGB", (64, 64), "red").save(source)
        with patch.object(encoding, "encode_webp_lossless", side_effect=OSError("encoder")), \
             patch.object(jxl, "pack_pixels", return_value=None) as pack:
            archive, _ = self.archive()
        pack.assert_called_once()
        with ArchiveReader(archive) as reader:
            self.assertEqual(reader.entries[0].codec, "raw")
            self.assertLess(reader.header.version_minor, 7)

    def test_multichannel_16bit_png_preserves_file_without_byte_depth_conversion(self):
        try:
            from imagecodecs import png_encode
        except ImportError:
            self.skipTest("imagecodecs PNG encoder is unavailable")
        source = self.src / "16-bit.png"
        data = np.arange(16 * 16 * 3, dtype=np.uint16).reshape(16, 16, 3)
        original = png_encode(data)
        source.write_bytes(original)
        archive, _ = self.archive()
        dest = self.root / "restore"
        self.assertEqual(extract_archive(archive, dest, quiet=True).originals, 1)
        self.assertEqual((dest / source.name).read_bytes(), original)
