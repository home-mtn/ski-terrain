"""Compact, exact-to-decode encodings for an exported terrain (docs/format.md).

Spline coefficients: quantized to `scale` metres, then planar-predicted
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
    """-> (meta, text). meta: rows, cols, z0, scale, r00 (the one large residual)."""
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
    r = np.frombuffer(_unb64_gz(text), dtype="<i2").astype(np.int64).reshape(meta["rows"], meta["cols"])
    r[0, 0] = meta["r00"]
    q = np.cumsum(np.cumsum(r, axis=1), axis=0)
    return q.astype(np.float64) * meta["scale"] + meta["z0"]


def encode_u8(a: np.ndarray) -> str:
    return _gz_b64(np.ascontiguousarray(a, dtype=np.uint8).tobytes())


def decode_u8(text: str, shape: tuple[int, int]) -> np.ndarray:
    return np.frombuffer(_unb64_gz(text), dtype=np.uint8).reshape(shape)
