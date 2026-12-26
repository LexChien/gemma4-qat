"""Low-memory streaming safetensors reader (os.pread) and sequential writer (< 500MB RAM)."""
from __future__ import annotations

import json
import os
import struct
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np


_DTYPE_TO_NP = {
    "U32": np.uint32,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "I8": np.int8,
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,  # raw 16-bit representation; convert via bf16_to_f32 / f32_to_bf16
}

_DTYPE_ITEMSIZE = {
    "U32": 4, "I32": 4, "I64": 8, "U8": 1, "I8": 1, "F32": 4, "F16": 2, "BF16": 2,
}


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> uint16 BF16 bit pattern."""
    u = np.asarray(f32, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    return ((u + rounding) >> 16).astype(np.uint16)


class PackReader:
    """Reads tensors or row slices from a safetensors pack via os.pread without mmap-ing the whole file."""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        hdr = json.loads(os.pread(self.fd, hdr_len, 8))
        self.metadata = hdr.pop("__metadata__", {})
        self.header: Dict[str, dict] = hdr
        self.base = 8 + hdr_len

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "PackReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def keys(self) -> List[str]:
        return list(self.header.keys())

    def has(self, name: str) -> bool:
        return name in self.header

    def shape(self, name: str) -> Tuple[int, ...]:
        return tuple(self.header[name]["shape"])

    def dtype(self, name: str) -> str:
        return self.header[name]["dtype"]

    def raw_bytes(self, name: str) -> bytes:
        e = self.header[name]
        s, t = e["data_offsets"]
        return os.pread(self.fd, t - s, self.base + s)

    def get(self, name: str) -> np.ndarray:
        e = self.header[name]
        s, t = e["data_offsets"]
        buf = os.pread(self.fd, t - s, self.base + s)
        return np.frombuffer(buf, dtype=_DTYPE_TO_NP[e["dtype"]]).reshape(e["shape"]).copy()

    def get_f32(self, name: str) -> np.ndarray:
        arr = self.get(name)
        if self.header[name]["dtype"] == "BF16":
            return bf16_bits_to_f32(arr)
        return arr.astype(np.float32)

    def get_row_slice(self, name: str, r0: int, r1: int) -> np.ndarray:
        e = self.header[name]
        s, _ = e["data_offsets"]
        shp = e["shape"]
        dt = _DTYPE_TO_NP[e["dtype"]]
        row_elems = int(np.prod(shp[1:])) if len(shp) > 1 else 1
        row_bytes = row_elems * _DTYPE_ITEMSIZE[e["dtype"]]
        n = r1 - r0
        buf = os.pread(self.fd, n * row_bytes, self.base + s + r0 * row_bytes)
        return np.frombuffer(buf, dtype=dt).reshape((n,) + tuple(shp[1:])).copy()

    def dequant_q4_tensor(self, base: str, r0: Optional[int] = None, r1: Optional[int] = None) -> np.ndarray:
        """Dequantize MLX affine 4-bit g32 tensor (or row slice [r0:r1]) into float32."""
        if r0 is None:
            wq = self.get(base + ".weight")
            sc = bf16_bits_to_f32(self.get(base + ".scales"))
            bi = bf16_bits_to_f32(self.get(base + ".biases"))
        else:
            wq = self.get_row_slice(base + ".weight", r0, r1)
            sc = bf16_bits_to_f32(self.get_row_slice(base + ".scales", r0, r1))
            bi = bf16_bits_to_f32(self.get_row_slice(base + ".biases", r0, r1))
        rows = wq.shape[0]
        sh = np.arange(8, dtype=np.uint32) * 4
        L = ((wq[..., None] >> sh) & np.uint32(15)).reshape(rows, -1, 32).astype(np.float32)
        return (L * sc[..., None] + bi[..., None]).reshape(rows, -1)


class StreamingSafetensorsWriter:
    """Writes a safetensors file sequentially with pre-declared tensor specs (< 200MB RAM)."""

    def __init__(self, out_path: str, specs: List[Tuple[str, str, Tuple[int, ...]]], metadata: Optional[dict] = None):
        self.out_path = out_path
        self.tmp_path = out_path + ".partial"
        self.specs = specs
        hdr: Dict[str, object] = {}
        if metadata:
            hdr["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        offset = 0
        self.expected_sizes: Dict[str, int] = {}
        for name, dt, shape in specs:
            nbytes = int(np.prod(shape)) * _DTYPE_ITEMSIZE[dt] if shape else _DTYPE_ITEMSIZE[dt]
            hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
            self.expected_sizes[name] = nbytes
            offset += nbytes
        hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        # Pad header to 8-byte alignment for clean mmap
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.f = open(self.tmp_path, "wb")
        self.f.write(struct.pack("<Q", len(hdr_bytes)))
        self.f.write(hdr_bytes)
        self._cursor = 0
        self._written_in_current = 0

    def write_chunk(self, name: str, data: bytes) -> None:
        exp_name = self.specs[self._cursor][0]
        assert name == exp_name, f"Out-of-order write: got {name}, expected {exp_name}"
        self.f.write(data)
        self._written_in_current += len(data)
        if self._written_in_current == self.expected_sizes[name]:
            self._cursor += 1
            self._written_in_current = 0
        elif self._written_in_current > self.expected_sizes[name]:
            raise ValueError(f"Overflow writing {name}: {self._written_in_current} > {self.expected_sizes[name]}")

    def write_tensor(self, name: str, arr: np.ndarray) -> None:
        raw = np.ascontiguousarray(arr).tobytes()
        self.write_chunk(name, raw)

    def copy_from_reader(self, reader: PackReader, src_name: str, dst_name: Optional[str] = None, chunk_bytes: int = 32 * 1024 * 1024) -> None:
        dst = dst_name or src_name
        e = reader.header[src_name]
        s, t = e["data_offsets"]
        rem = t - s
        pos = reader.base + s
        while rem > 0:
            n = min(rem, chunk_bytes)
            self.write_chunk(dst, os.pread(reader.fd, n, pos))
            pos += n
            rem -= n

    def finalize(self) -> None:
        assert self._cursor == len(self.specs) and self._written_in_current == 0, (
            f"Incomplete safetensors write: {self._cursor}/{len(self.specs)}"
        )
        self.f.flush()
        self.f.close()
        os.rename(self.tmp_path, self.out_path)
