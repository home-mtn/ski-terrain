"""Compact, exact-to-decode encodings for an exported terrain (docs/format.md).

Spline coefficients: quantized to `scale` meters, then planar-predicted
(r = second difference: d/dy of d/dx, so a plane becomes all zeros) and stored
as little-endian int16, gzip-compressed, base64 text. A reader needs only gzip and
two prefix sums, in any language, and gets exactly the same float64 coefficients
(`q * scale + z0`).

Surface classes: uint8, gzip, base64.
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
    """Pack spline coefficients into text.

    Args:
        coef: 2-D array of coefficients, in meters.
        scale: Step they're rounded to, in meters. The error is at most half of it.

    Returns:
        (meta, text). `meta` is what `decode_coefficients` needs: rows, cols, z0, scale, and r00, the
        one residual too large for int16.

    Raises:
        ValueError: If the ground is too rough for int16 residuals at this scale.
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
    """Unpack what `encode_coefficients` made.

    Args:
        meta: The dict it returned.
        text: The text it returned.

    Returns:
        (rows, cols) float64 coefficients, in meters, rounded to the scale in `meta`.
    """
    r = np.frombuffer(_unb64_gz(text), dtype="<i2").astype(np.int64).reshape(meta["rows"], meta["cols"])
    r[0, 0] = meta["r00"]
    q = np.cumsum(np.cumsum(r, axis=1), axis=0)
    return q.astype(np.float64) * meta["scale"] + meta["z0"]


def encode_u8(a: np.ndarray) -> str:
    """Pack an array of bytes into text.

    Args:
        a: Array of values from 0 to 255. Its shape isn't stored.

    Returns:
        Base64 text of the gzipped bytes, row by row.
    """
    return _gz_b64(np.ascontiguousarray(a, dtype=np.uint8).tobytes())


def decode_u8(text: str, shape: tuple[int, int]) -> np.ndarray:
    """Unpack what `encode_u8` made.

    Args:
        text: The text it returned.
        shape: Shape of the original array.

    Returns:
        A read-only uint8 array.
    """
    return np.frombuffer(_unb64_gz(text), dtype=np.uint8).reshape(shape)
