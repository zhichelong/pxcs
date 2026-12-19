"""Quantization must not turn black/white changes into cyclic byte noise."""
import unittest
import numpy as np

from pxc_core.image_io import ImageData
from pxcs_core.codec import (
    encode_zlib_residual, decode_zlib_residual, encode_residual_with_preview,
    decode_keyframe, reconstruct_image, make_residual, quantize_residual,
    _quant_lut,
)
from pxcs_core.container import ArchiveEntry


class QuantizationBoundaryTests(unittest.TestCase):
    def test_binary_residuals_roundtrip_through_both_codecs(self):
        base = np.zeros((16, 16, 1), dtype=np.uint8)
        base[::2] = 1
        changed = base.copy()
        changed[4:7, 3:7] ^= 1
        reference = ImageData("1", 16, 16, base)
        target = ImageData("1", 16, 16, changed)

        for codec in ("pxc_residual", "zlib_residual"):
            with self.subTest(codec=codec):
                if codec == "pxc_residual":
                    payload, preview = encode_residual_with_preview(
                        reference, target, 8, centered=True
                    )
                else:
                    payload, preview = encode_zlib_residual(
                        reference, target, quant=0, centered=True
                    )
                entry = ArchiveEntry(
                    1, "binary.png", "image", codec, width=16, height=16, mode="1",
                    centered=True, pixel_sha256=preview.pixel_hash.hex(),
                )
                if codec == "pxc_residual":
                    actual = reconstruct_image(reference, decode_keyframe(payload), entry)
                else:
                    actual = decode_zlib_residual(payload, entry, reference)
                np.testing.assert_array_equal(actual.data, changed)

    def test_every_supported_step_has_a_bound_for_all_sample_pairs(self):
        ref=np.arange(256,dtype=np.int16)[:,None]
        target=np.arange(256,dtype=np.int16)[None,:]
        for quant in range(1,256):
            encoded=_quant_lut(quant)[target-ref+255].astype(np.int16)
            actual=(ref+encoded-128)&255
            self.assertLess(int(np.abs(actual-target).max()),quant)

    def test_uncentered_zero_fraction_uses_zero_not_128(self):
        ref=ImageData('RGB',8,8,np.full((8,8,3),100,np.uint8))
        target=ImageData('RGB',8,8,np.full((8,8,3),105,np.uint8))
        payload,preview=encode_zlib_residual(ref,target,quant=12,centered=False,min_zero_fraction=.9)
        self.assertTrue(payload)
        self.assertTrue(np.all(preview.data==100))
    def test_all_8bit_pairs_stay_between_source_and_reference(self):
        ref=np.broadcast_to(np.arange(256,dtype=np.uint8)[:,None,None],(256,256,3)).copy()
        target=np.broadcast_to(np.arange(256,dtype=np.uint8)[None,:,None],ref.shape).copy()
        first=ImageData('RGB',256,256,ref)
        current=ImageData('RGB',256,256,target)
        for quant in [1,2,8,12,16,24,127,128,255]:
            for centered in [True,False]:
                with self.subTest(quant=quant,centered=centered):
                    payload,preview=encode_zlib_residual(first,current,quant=quant,centered=centered)
                    error=np.abs(preview.data.astype(np.int16)-target.astype(np.int16))
                    self.assertLess(int(error.max()),quant)
                    self.assertTrue(np.all(preview.data>=np.minimum(ref,target)))
                    self.assertTrue(np.all(preview.data<=np.maximum(ref,target)))
                    entry=ArchiveEntry(1,'image.jpg','image','zlib_residual',
                        width=256,height=256,mode='RGB',centered=centered,quant=quant,
                        pixel_sha256=preview.pixel_hash.hex())
                    np.testing.assert_array_equal(decode_zlib_residual(payload,entry,first).data,preview.data)
        np.testing.assert_array_equal(first.data,ref)
        np.testing.assert_array_equal(current.data,target)

    def test_pxc_preview_uses_the_same_bounded_quantization(self):
        for mode,channels in [('L',1),('RGB',3),('RGBA',4),('CMYK',4)]:
            ref=np.zeros((8,8,channels),np.uint8);ref[::2]=255
            target=255-ref
            first=ImageData(mode,8,8,ref);current=ImageData(mode,8,8,target)
            for centered in [True,False]:
                payload,preview=encode_residual_with_preview(first,current,8,quant=12,centered=centered)
                self.assertLess(int(np.abs(preview.data.astype(np.int16)-target.astype(np.int16)).max()),12)
                entry=ArchiveEntry(1,'image.jpg','image','pxc_residual',width=8,height=8,
                    mode=mode,quant=12,centered=centered,pixel_sha256=preview.pixel_hash.hex())
                np.testing.assert_array_equal(reconstruct_image(first,decode_keyframe(payload),entry).data,preview.data)

    def test_existing_modular_payload_remains_decodable(self):
        import zlib
        ref=ImageData('RGB',8,8,np.full((8,8,3),255,np.uint8))
        payload=zlib.compress(np.full((8,8,3),128,np.uint8).tobytes())
        entry=ArchiveEntry(1,'old.jpg','image','zlib_residual',width=8,height=8,
            mode='RGB',quant=12,centered=True,lossy=True)
        self.assertTrue(np.all(decode_zlib_residual(payload,entry,ref).data==255))

    def test_bare_modular_residual_requires_reference_before_quantization(self):
        ref=ImageData('RGB',8,8,np.full((8,8,3),255,np.uint8))
        target=ImageData('RGB',8,8,np.zeros((8,8,3),np.uint8))
        with self.assertRaises(ValueError):
            quantize_residual(make_residual(ref,target),12)


if __name__=='__main__':unittest.main()
