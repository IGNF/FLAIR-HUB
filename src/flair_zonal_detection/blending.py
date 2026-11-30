"""Seam blending for zonal inference.

With ``blend_width = b > 0`` each tile contributes its core extended by ``b``
pixels taken from its margin, weighted by a linear ramp. Where two tiles meet,
the weights cross-fade over ``2 b`` pixels around the seam; elsewhere a single
tile contributes and its prediction is written directly.

No extra forward pass is needed. Only seam regions are accumulated as logits on
the CPU; memory is about one vertical seam band (image height x 2 b x classes,
float32), as tiles are produced column by column.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import torch

Rect = Tuple[int, int, int, int]  # top, left, bottom, right (exclusive), output pixels


def _ramp(length: int, blend: int, ramp_start: bool, ramp_end: bool) -> np.ndarray:
    """1-D weights in (0, 1]: linear rise over 2*blend pixels from ramped edges."""
    distance = np.arange(length, dtype=np.float32)
    weights = np.ones(length, dtype=np.float32)
    if ramp_start:
        weights = np.minimum(weights, (distance + 0.5) / (2 * blend))
    if ramp_end:
        weights = np.minimum(weights, (length - distance - 0.5) / (2 * blend))
    return np.clip(weights, 1e-3, 1.0)


class SeamBlender:
    """Accumulate weighted logits on a block grid; flush blocks once complete."""

    def __init__(self, image_hw: Tuple[int, int], tile_rects: list, blend: int,
                 block: int = 64) -> None:
        self.height, self.width = image_hw
        self.blend = int(blend)
        self.block = int(block)
        rows = -(-self.height // self.block)
        cols = -(-self.width // self.block)
        # Number of tiles expected to contribute to each block.
        self.expected = np.zeros((rows, cols), dtype=np.int32)
        for rect in tile_rects:
            r0, c0, r1, c1 = self._block_span(rect)
            self.expected[r0:r1, c0:c1] += 1
        self.received = np.zeros_like(self.expected)
        self.pending: Dict[Tuple[int, int], list] = {}

    def extended_rect(self, core: Rect) -> Rect:
        top, left, bottom, right = core
        b = self.blend
        return (max(0, top - b), max(0, left - b),
                min(self.height, bottom + b), min(self.width, right + b))

    def _block_span(self, rect: Rect) -> Rect:
        top, left, bottom, right = rect
        bs = self.block
        return top // bs, left // bs, -(-bottom // bs), -(-right // bs)

    def weights(self, rect: Rect) -> np.ndarray:
        """Separable ramp; no ramp on sides that touch the image border."""
        top, left, bottom, right = rect
        wy = _ramp(bottom - top, self.blend, top > 0, bottom < self.height)
        wx = _ramp(right - left, self.blend, left > 0, right < self.width)
        return wy[:, None] * wx[None, :]

    def add(self, rect: Rect, logits: torch.Tensor, reduced: np.ndarray,
            finalize: Callable[[np.ndarray], np.ndarray],
            write: Callable[[np.ndarray, Rect], None]) -> None:
        """Contribute one tile.

        rect: extended rectangle in output pixels.
        logits: (C, h, w) tensor on any device for ``rect``.
        reduced: tile prediction already finalized for ``rect`` (used where the
            tile is the only contributor).
        finalize: maps blended (C, h, w) float32 logits to the written array.
        write: writes an array (bands, h, w) at a rectangle.
        """
        top, left, bottom, right = rect
        r0, c0, r1, c1 = self._block_span(rect)
        bs = self.block
        # One write for the whole tile. Seam blocks are rewritten with the blend
        # once all their contributors have arrived; no later tile touches a
        # completed block, so the blended values are final.
        write(reduced, rect)
        weight = None
        host_logits = None  # one device->host copy per tile, only if a seam block needs it
        for br in range(r0, r1):
            for bc in range(c0, c1):
                bt, bl = br * bs, bc * bs
                bb, br_ = min(bt + bs, self.height), min(bl + bs, self.width)
                it, il = max(bt, top), max(bl, left)
                ib, ir = min(bb, bottom), min(br_, right)
                if it >= ib or il >= ir:
                    continue
                ys, xs = slice(it - top, ib - top), slice(il - left, ir - left)
                if self.expected[br, bc] == 1:
                    continue
                if weight is None:
                    weight = self.weights(rect)
                    host_logits = (logits.detach().to(torch.float16).cpu().numpy()
                                   if torch.is_tensor(logits) else np.asarray(logits))
                key = (br, bc)
                if key not in self.pending:
                    channels = logits.shape[0]
                    self.pending[key] = [
                        np.zeros((channels, bb - bt, br_ - bl), dtype=np.float32),
                        np.zeros((bb - bt, br_ - bl), dtype=np.float32),
                    ]
                acc, wsum = self.pending[key]
                w = weight[ys, xs]
                part = host_logits[:, ys, xs].astype(np.float32)
                acc[:, it - bt:ib - bt, il - bl:ir - bl] += part * w
                wsum[it - bt:ib - bt, il - bl:ir - bl] += w
                self.received[br, bc] += 1
                if self.received[br, bc] >= self.expected[br, bc]:
                    acc, wsum = self.pending.pop(key)
                    write(finalize(acc / np.maximum(wsum, 1e-6)), (bt, bl, bb, br_))

    def flush(self, finalize, write) -> None:
        """Write whatever is left (only reached if a tile was skipped)."""
        bs = self.block
        for (br, bc), (acc, wsum) in list(self.pending.items()):
            write(finalize(acc / np.maximum(wsum, 1e-6)), (br * bs, bc * bs,
                  br * bs + acc.shape[1], bc * bs + acc.shape[2]))
        self.pending.clear()

    @property
    def pending_bytes(self) -> int:
        return sum(a.nbytes + w.nbytes for a, w in self.pending.values())
