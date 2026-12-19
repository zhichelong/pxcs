"""Aspect-preserving descriptors, pixel-coverage grouping and reference selection.

Descriptors guide compression only. Archived samples keep their full dimensions,
bit depth and channel values; every chosen residual uses the original codec.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, TypeVar
import zlib

import numpy as np
from PIL import Image

LONG_EDGE = 120
TOLERANCE = 3
MIN_MATCH = 0.50
MIN_EDGE_MATCH = 0.25
_T = TypeVar("_T")


def thumbnail(path: Path, *, size: int = LONG_EDGE) -> Optional[np.ndarray]:
    """Return proportional gray/RGB/alpha hints, or None for an unreadable image."""
    try:
        with Image.open(path) as image:
            width, height = image.size
            target = (
                max(1, round(width * size / max(width, height))),
                max(1, round(height * size / max(width, height))),
            )
            # JPEG draft dimensions may round. Derive the final shape from the
            # original header, before requesting decoder downsampling.
            try:
                image.draft("RGB", (target[0] * 4, target[1] * 4))
            except (OSError, ValueError):
                pass
            if image.mode.startswith("I;16") or image.mode == "I":
                values = np.asarray(image, dtype=np.int64)
                values = (values >> 8).clip(0, 255).astype(np.uint8)
                image = Image.fromarray(values, "L")
            rgb = image.convert("RGB").resize(target, Image.Resampling.BILINEAR)
            gray = np.asarray(rgb.convert("L"), dtype=np.int16)
            color = np.asarray(rgb, dtype=np.int16)
            if "A" in image.getbands():
                alpha = np.asarray(
                    image.getchannel("A").resize(target, Image.Resampling.BILINEAR),
                    dtype=np.int16,
                )
            else:
                alpha = np.full(gray.shape, 255, dtype=np.int16)
            return np.concatenate((gray[..., None], color, alpha[..., None]), axis=2)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def metrics(
    first: np.ndarray, second: np.ndarray, tolerance: int = TOLERANCE
) -> tuple[float, float, float]:
    """Return full coverage, informative-edge coverage, and clipped absolute error.

    Gray and alpha use the requested tolerance. RGB has a separate fixed guard
    so equal-luminance recolors do not look like identical pictures. Border-flat
    shared backgrounds contribute to full coverage but not foreground evidence.
    """
    if first.shape != second.shape:
        return 0.0, 0.0, 255.0
    first = first.astype(np.int16, copy=False)
    second = second.astype(np.int16, copy=False)
    difference = np.abs(first - second)
    if first.ndim == 2:
        matches = difference <= tolerance
        grays = (first, second)
    else:
        matches = (
            (difference[..., 0] <= tolerance)
            & (difference[..., 1:4].max(axis=2) <= 8)
            & (difference[..., 4] <= tolerance)
        )
        grays = (first[..., 0], second[..., 0])
    edges = np.zeros(grays[0].shape, dtype=bool)
    for gray in grays:
        edges[1:] |= np.abs(gray[1:] - gray[:-1]) > 8
        edges[:, 1:] |= np.abs(gray[:, 1:] - gray[:, :-1]) > 8
    borders = [
        np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        for gray in grays
    ]
    backgrounds = [float(np.median(border)) for border in borders]
    if abs(backgrounds[0] - backgrounds[1]) <= tolerance and all(
        float(np.mean(np.abs(border - background) <= tolerance)) >= 0.5
        for border, background in zip(borders, backgrounds)
    ):
        background = (
            (np.abs(grays[0] - backgrounds[0]) <= tolerance)
            & (np.abs(grays[1] - backgrounds[1]) <= tolerance)
        )
        edges &= ~background
    coverage = float(matches.mean())
    edge_coverage = float(matches[edges].mean()) if edges.any() else coverage
    return coverage, edge_coverage, float(np.minimum(difference, 64).mean())


def cluster(
    group: list[_T],
    thumbs: list[Optional[np.ndarray]],
    *,
    minimum: float = MIN_MATCH,
    tolerance: int = TOLERANCE,
) -> list[list[_T]]:
    """Greedy clusters compare several anchors, preserving input order within each.

    Keep the first seven members and the latest member as bounded representatives.
    This allows a later variant to match a non-root image without retaining all
    full-resolution pictures or comparing all full descriptors within a cluster.
    """
    clusters: list[list[_T]] = []
    representatives: list[list[int]] = []
    for index, (item, thumb) in enumerate(zip(group, thumbs)):
        best = None
        best_score = None
        if thumb is not None:
            for number, candidates in enumerate(representatives):
                for candidate in candidates:
                    coverage, edge_coverage, error = metrics(
                        thumb, thumbs[candidate], tolerance
                    )
                    if coverage >= minimum and edge_coverage >= MIN_EDGE_MATCH:
                        score = (1 - coverage, error, number)
                        if best_score is None or score < best_score:
                            best, best_score = number, score
        if best is None:
            clusters.append([item])
            representatives.append([index] if thumb is not None else [])
        else:
            clusters[best].append(item)
            if len(representatives[best]) < 8:
                representatives[best].append(index)
            else:
                representatives[best][-1] = index
    return clusters


def plan_tree(
    thumbs: list[Optional[np.ndarray]],
    key_index: int,
    max_depth: int = 6,
    max_children: int = 8,
    *,
    quant: int = 0,
    tolerance: int = TOLERANCE,
) -> list[int]:
    """Rank legal predecessors by coverage, then try four thumbnail residuals.

    Compressed thumbnail residual size is a hint, not a proof of the final payload
    size. The full encoder still performs its normal raw-size fallback. Missing
    thumbnails affect only their own links, not every other member of the group.
    """
    count = len(thumbs)
    parents = [-1] * count
    depths = [0] * count
    children = [0] * count
    if quant > 0:
        from ..codec import _quant_lut
        quantizer = _quant_lut(quant)
    else:
        quantizer = None
    if count <= 1 or key_index < 0:
        return parents
    for index in range(key_index + 1, count):
        current = thumbs[index]
        if current is None:
            parents[index] = key_index
            depths[index] = 1
            continue
        eligible = [
            candidate for candidate in range(key_index, index)
            if candidate == key_index or (
                depths[candidate] < max_depth and children[candidate] < max_children
            )
        ]
        # Large groups screen on a sparse grid before full descriptor work.
        # This avoids quadratic work over the full 120-edge descriptor.
        if len(eligible) > 128:
            sy = max(1, current.shape[0] // 12)
            sx = max(1, current.shape[1] // 12)
            sparse = current[::sy, ::sx].astype(np.int16)

            def coarse(candidate):
                other = thumbs[candidate]
                if other is None or other.shape != current.shape:
                    return float("inf"), candidate
                other = other[::sy, ::sx].astype(np.int16)
                return float(np.minimum(np.abs(sparse - other), 64).mean()), candidate

            eligible = sorted(eligible, key=coarse)[:16]
            if key_index not in eligible:
                eligible.append(key_index)
        candidates = []
        for candidate in eligible:
            other = thumbs[candidate]
            if other is None or other.shape != current.shape:
                continue
            coverage, _edges, error = metrics(current, other, tolerance)
            candidates.append(((1 - coverage, error, candidate), candidate))
        best = key_index
        best_cost = None
        for _score, candidate in sorted(candidates)[:4]:
            other = thumbs[candidate]
            data = (current[..., 1:] if current.ndim == 3 else current).astype(np.uint8)
            ref = (other[..., 1:] if other.ndim == 3 else other).astype(np.uint8)
            if quantizer is not None:
                # Quantize true signed differences before modulo reduction,
                # matching the full-resolution encoder (including 0/255 edges).
                signed = np.subtract(data, ref, dtype=np.int16)
                residual = quantizer[signed + 255]
            else:
                residual = np.subtract(data, ref, dtype=np.uint8)
            cost = (
                len(zlib.compress(memoryview(np.ascontiguousarray(residual)), 1)),
                depths[candidate],
                candidate,
            )
            if best_cost is None or cost < best_cost:
                best, best_cost = candidate, cost
        parents[index] = best
        depths[index] = depths[best] + 1
        children[best] += 1
    return parents
