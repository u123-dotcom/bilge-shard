"""Zero-dependency streaming safetensors reader for 8 GB RAM machines.

Reads BF16, F16, and F32 tensors directly from single or sharded Hugging Face
safetensors checkpoints without loading full shard files into RAM or requiring PyTorch.
Uses macOS F_NOCACHE when available so reading 18 GB checkpoints never bloats system page cache.
"""

from __future__ import annotations

import fcntl
import json
import os
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# macOS F_NOCACHE constant (avoids polluting unified buffer cache on 8 GB Macs)
F_NOCACHE = 48


def _enable_nocache(fd: int) -> None:
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
    except OSError:
        pass


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Convert raw little-endian BF16 bytes to float32 numpy array."""
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert float32 array to raw little-endian BF16 bytes (round-to-nearest-even)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # Round to nearest even
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return bf16.tobytes()


class SafetensorsCheckpoint:
    """Streaming reader over a Hugging Face model directory (single or multi-shard safetensors)."""

    def __init__(self, model_dir: str | Path, use_nocache: bool = True):
        self.model_dir = Path(model_dir)
        self.use_nocache = use_nocache
        self.config: Dict = {}
        self._tensor_index: Dict[str, Tuple[Path, int, str, Tuple[int, ...], int, int]] = {}
        # Maps tensor_name -> (filepath, data_base_offset, dtype, shape, rel_start, rel_end)
        self._load_metadata()

    def _load_metadata(self) -> None:
        cfg_path = self.model_dir / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = json.load(f)

        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shard_files = sorted({self.model_dir / fname for fname in idx["weight_map"].values()})
        else:
            single = self.model_dir / "model.safetensors"
            if single.exists():
                shard_files = [single]
            else:
                shard_files = sorted(self.model_dir.glob("*.safetensors"))

        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")

        for sf in shard_files:
            self._index_file(sf)

    def _index_file(self, path: Path) -> None:
        with open(path, "rb") as f:
            hdr_len_bytes = f.read(8)
            if len(hdr_len_bytes) < 8:
                raise ValueError(f"Invalid safetensors file (too short): {path}")
            (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
            hdr_raw = f.read(hdr_len)
            header = json.loads(hdr_raw.decode("utf-8"))
            data_base = 8 + hdr_len

            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                dtype = meta["dtype"]
                shape = tuple(int(d) for d in meta["shape"])
                start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                self._tensor_index[name] = (path, data_base, dtype, shape, start, end)

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_index

    def tensor_names(self) -> List[str]:
        return list(self._tensor_index.keys())

    def tensor_meta(self, name: str) -> Tuple[str, Tuple[int, ...]]:
        _, _, dtype, shape, _, _ = self._tensor_index[name]
        return dtype, shape

    def read_tensor_f32(self, name: str) -> np.ndarray:
        """Read a single full tensor into float32 (only call for 1D/2D tensors that fit comfortably)."""
        path, data_base, dtype, shape, start, end = self._tensor_index[name]
        nbytes = end - start
        fd = os.open(path, os.O_RDONLY)
        try:
            if self.use_nocache:
                _enable_nocache(fd)
            raw = os.pread(fd, nbytes, data_base + start)
        finally:
            os.close(fd)
        return self._decode_f32(raw, dtype, shape)

    def iter_tensor_rows_f32(
        self, name: str, row_chunk: int = 1024
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """Stream a 2D tensor row-by-row in chunks to keep RAM tiny (ideal for 144k vocab matrices)."""
        path, data_base, dtype, shape, start, end = self._tensor_index[name]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D tensor for row streaming, got {name} with shape {shape}")
        rows, cols = shape
        elem_size = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
        row_bytes = cols * elem_size

        fd = os.open(path, os.O_RDONLY)
        try:
            if self.use_nocache:
                _enable_nocache(fd)
            for r0 in range(0, rows, row_chunk):
                r1 = min(r0 + row_chunk, rows)
                n_rows = r1 - r0
                offset = data_base + start + r0 * row_bytes
                raw = os.pread(fd, n_rows * row_bytes, offset)
                yield r0, self._decode_f32(raw, dtype, (n_rows, cols))
        finally:
            os.close(fd)

    @staticmethod
    def _decode_f32(raw: bytes, dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def write_safetensors(path: str | Path, tensors: Dict[str, Tuple[str, np.ndarray]]) -> None:
    """Write a safetensors file from {name: (dtype_str, float32_array)} without external deps."""
    header: Dict[str, Dict] = {}
    blobs: List[bytes] = []
    offset = 0

    for name, (dtype, arr) in tensors.items():
        if dtype == "BF16":
            raw = f32_to_bf16_bytes(arr)
        elif dtype == "F16":
            raw = np.ascontiguousarray(arr, dtype=np.float16).tobytes()
        elif dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        else:
            raise ValueError(f"Unsupported output dtype: {dtype}")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
