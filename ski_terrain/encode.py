"""Compact text encoding for exported terrain (docs/format.md).

B-spline coefficients are quantized, replaced by their residuals, and stored as little-endian int16,
gzipped, in base64. The prediction assumes the ground is a plane, so the residuals are second
differences (d/dy of d/dx) and two prefix sums undo them.

Surface types are stored as uint8, gzipped, in base64.

Definitions:
    B-spline: A smooth curve or surface built from polynomial pieces. Its shape is set by numbers
        called coefficients.
    Quantize: To round values to evenly spaced steps so they take less space.
    Residual: The difference between a value and what was predicted for it.
    Prefix sum: A running total.
    Base64: A way to write binary data as plain text.
    Little-endian: A byte order that puts the least significant byte first.
"""

from __future__ import annotations

import base64
import gzip

import numpy as np

COEF_SCALE = 0.01  # m


def _gz_b64(raw: bytes) -> str:
    # mtime=0: deterministic output, so the same terrain gives the same file
    return base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")


def _unb64_gz(text: str) -> bytes:
    return gzip.decompress(base64.b64decode(text))


def encode_coefficients(coef: np.ndarray, scale: float = COEF_SCALE) -> tuple[dict, str]:
    """Compress spline coefficients to base64 text.

    Args:
        coef: 2-D array of coefficients in meters.
        scale: Quantization step in meters. The rounding error is at most half a step.

    Returns:
        (meta, text). `decode_coefficients` needs both. In `meta`, `r00` is the first residual, stored
        separately because it can overflow int16.

    Raises:
        ValueError: If the terrain is too rough to fit in int16 at this scale.
    """
    coef = np.asarray(coef, dtype=np.float64)
    z0 = float(np.floor(coef.min()))
    q = np.round((coef - z0) / scale).astype(np.int64)
    r = np.diff(np.diff(q, axis=1, prepend=0), axis=0, prepend=0)
    r00 = int(r[0, 0])
    r[0, 0] = 0
    if np.abs(r).max() > 32767:
        raise ValueError("terrain too rough for int16 residuals; use a coarser scale")
    meta = {"rows": int(q.shape[0]), "cols": int(q.shape[1]), "z0": z0, "scale": scale, "r00": r00}
    return meta, _gz_b64(r.astype("<i2").tobytes())


def decode_coefficients(meta: dict, text: str) -> np.ndarray:
    """Reverse `encode_coefficients`.

    Args:
        meta: Metadata from `encode_coefficients`.
        text: Encoded text from `encode_coefficients`.

    Returns:
        (rows, cols) float64 array in meters, rounded to the quantization step.
    """
    r = np.frombuffer(_unb64_gz(text), dtype="<i2").astype(np.int64).reshape(meta["rows"], meta["cols"])
    r[0, 0] = meta["r00"]
    q = np.cumsum(np.cumsum(r, axis=1), axis=0)
    return q.astype(np.float64) * meta["scale"] + meta["z0"]


def encode_u8(a: np.ndarray) -> str:
    """Compress a uint8 array to base64 text.

    Args:
        a: Array to encode. The shape isn't stored, so `decode_u8` needs it again.

    Returns:
        Base64 of the gzipped bytes, in row-major order.
    """
    return _gz_b64(np.ascontiguousarray(a, dtype=np.uint8).tobytes())


def decode_u8(text: str, shape: tuple[int, int]) -> np.ndarray:
    """Reverse `encode_u8`.

    Args:
        text: Encoded text from `encode_u8`.
        shape: Shape of the original array.

    Returns:
        Read-only uint8 array.
    """
    return np.frombuffer(_unb64_gz(text), dtype=np.uint8).reshape(shape)
