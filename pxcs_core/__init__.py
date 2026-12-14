"""PXCS 核心包。"""
from pxc_core.i18n import ensure_stdio_utf8
from .format import VERSION_STRING
from PIL import Image

# Shared by scanning and encoding regardless of the imported operation module.
Image.MAX_IMAGE_PIXELS = 300_000_000

ensure_stdio_utf8()

__all__ = ["VERSION_STRING"]
