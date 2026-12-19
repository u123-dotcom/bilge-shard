"""BilgeShard Converter: Streaming Safetensors -> Hot-Attention / Cold-Tiled-MLP (.bshard).

Designed to convert 18 GB Bilge-9B-base checkpoints on an 8 GB M2 MacBook Air
while keeping peak RAM under ~500 MB (streams one tensor or row-chunk at a time).
"""

from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from .safetensors_stream import SafetensorsCheckpoint

QTYPE_Q4_0 = 1  # 18 bytes per 32 weights (4.5 bpw, symmetric)
QTYPE_Q2_A = 2  # 12 bytes per 32 weights (3.0 bpw, asymmetric min+scale)
GROUP_SIZE = 32

QuantProfile = Literal["q4_all", "mixed_q4_q2", "q2_mlp"]


def quantize_q4_0(mat_f32: np.ndarray) -> bytes:
    """Quantize a 2D float32 matrix [rows, cols] (cols % 32 == 0) to Q4_0 binary layout.

    Block layout (18 bytes per 32 weights):
      - [0:2]  float16 scale (little-endian)
      - [2:18] uint8[16] where low nibble = w[0..15] + 8, high nibble = w[16..31] + 8
    """
    assert mat_f32.ndim == 2, f"Expected 2D matrix, got {mat_f32.shape}"
    rows, cols = mat_f32.shape
    assert cols % GROUP_SIZE == 0, f"cols={cols} must be divisible by {GROUP_SIZE}"

    n_blocks = rows * (cols // GROUP_SIZE)
    blocks = np.ascontiguousarray(mat_f32, dtype=np.float32).reshape(n_blocks, GROUP_SIZE)

    amax = np.max(np.abs(blocks), axis=1)  # [n_blocks]
    scales = (amax / 7.0).astype(np.float32)
    scales_f16 = scales.astype(np.float16)
    # Use the exact rounded float16 scale for quantization to minimize quantization error
    scales_exact = scales_f16.astype(np.float32)
    inv_scales = np.where(scales_exact > 0.0, 1.0 / scales_exact, 0.0)

    q = np.rint(blocks * inv_scales[:, None]).astype(np.int32)
    q = np.clip(q, -8, 7)
    u = (q + 8).astype(np.uint8)  # [n_blocks, 32], values in 0..15

    packed = (u[:, :16] & np.uint8(0x0F)) | ((u[:, 16:] & np.uint8(0x0F)) << np.uint8(4))

    # Interleave 2-byte scale_f16 + 16-byte packed nibbles = 18 bytes/block
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:] = packed
    return out.tobytes()


def quantize_q2_a(mat_f32: np.ndarray) -> bytes:
    """Quantize a 2D float32 matrix [rows, cols] (cols % 32 == 0) to Q2_A asymmetric layout.

    Block layout (12 bytes per 32 weights, 3.0 bpw):
      - [0:2]  float16 scale = (max - min) / 3.0
      - [2:4]  float16 wmin  = min(block)
      - [4:12] uint8[8] where byte k packs q[k], q[k+8], q[k+16], q[k+24] (2 bits each)
    """
    assert mat_f32.ndim == 2, f"Expected 2D matrix, got {mat_f32.shape}"
    rows, cols = mat_f32.shape
    assert cols % GROUP_SIZE == 0, f"cols={cols} must be divisible by {GROUP_SIZE}"

    n_blocks = rows * (cols // GROUP_SIZE)
    blocks = np.ascontiguousarray(mat_f32, dtype=np.float32).reshape(n_blocks, GROUP_SIZE)

    wmin = np.min(blocks, axis=1)
    wmax = np.max(blocks, axis=1)
    scales = ((wmax - wmin) / 3.0).astype(np.float32)

    wmin_f16 = wmin.astype(np.float16)
    scales_f16 = scales.astype(np.float16)
    wmin_exact = wmin_f16.astype(np.float32)
    scales_exact = scales_f16.astype(np.float32)
    inv_scales = np.where(scales_exact > 0.0, 1.0 / scales_exact, 0.0)

    q = np.rint((blocks - wmin_exact[:, None]) * inv_scales[:, None]).astype(np.int32)
    q = np.clip(q, 0, 3).astype(np.uint8)

    packed = (
        q[:, 0:8]
        | (q[:, 8:16] << np.uint8(2))
        | (q[:, 16:24] << np.uint8(4))
        | (q[:, 24:32] << np.uint8(6))
    )

    out = np.empty((n_blocks, 12), dtype=np.uint8)
    out[:, 0:2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:4] = wmin_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 4:12] = packed
    return out.tobytes()


def quantize_matrix(mat_f32: np.ndarray, qtype: int) -> bytes:
    if qtype == QTYPE_Q4_0:
        return quantize_q4_0(mat_f32)
    if qtype == QTYPE_Q2_A:
        return quantize_q2_a(mat_f32)
    raise ValueError(f"Unsupported qtype: {qtype}")


def bytes_per_block(qtype: int) -> int:
    return 18 if qtype == QTYPE_Q4_0 else 12


def _select_mlp_qtype(layer_idx: int, num_layers: int, profile: QuantProfile) -> int:
    if profile == "q4_all":
        return QTYPE_Q4_0
    if profile == "q2_mlp":
        return QTYPE_Q2_A
    if profile == "mixed_q4_q2":
        # Protect first 2 and last 2 layers (most sensitive to quantization error)
        edge = min(2, num_layers // 4)
        if layer_idx < edge or layer_idx >= num_layers - edge:
            return QTYPE_Q4_0
        return QTYPE_Q2_A
    raise ValueError(f"Unknown quant profile: {profile}")


def convert_hf_to_bshard(
    model_dir: str | Path,
    out_dir: str | Path,
    profile: QuantProfile = "mixed_q4_q2",
    tile_size: int = 64,
    neuron_stats_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> Path:
    """Convert a Hugging Face Qwen3 / Bilge-9B-base checkpoint into a .bshard directory."""
    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    out_dir = Path(out_dir)
    layers_dir = out_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    ckpt = SafetensorsCheckpoint(model_dir, use_nocache=True)
    cfg = ckpt.config

    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_params = cfg.get("rope_parameters") or {}
    rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", 1000000.0)))
    max_pos = int(cfg.get("max_position_embeddings", 40960))
    tie_embeddings = bool(cfg.get("tie_word_embeddings", False))

    if tile_size % GROUP_SIZE != 0 or intermediate_size % tile_size != 0:
        raise ValueError(
            f"tile_size={tile_size} must be a multiple of {GROUP_SIZE} and divide intermediate_size={intermediate_size}"
        )
    num_tiles = intermediate_size // tile_size

    neuron_stats: Optional[np.ndarray] = None
    if neuron_stats_path is not None:
        neuron_stats = np.load(neuron_stats_path)
        if neuron_stats.shape != (num_layers, intermediate_size):
            raise ValueError(
                f"neuron_stats shape {neuron_stats.shape} != expected ({num_layers}, {intermediate_size})"
            )

    if verbose:
        print(
            f"[BilgeShard Converter] Model: {cfg.get('model_type', 'qwen3')} | "
            f"layers={num_layers} hidden={hidden_size} inter={intermediate_size} "
            f"heads={num_heads}/{num_kv_heads} head_dim={head_dim} vocab={vocab_size}"
        )
        pack_msg = "ON (Turkish Hot-Neuron Packed)" if neuron_stats is not None else "OFF"
        print(
            f"[BilgeShard Converter] Profile={profile} | down_proj tile_size={tile_size} "
            f"({num_tiles} tiles/layer) | Hot-Neuron Packing={pack_msg}"
        )

    # Copy tokenizer files if present so the .bshard directory is self-contained
    for tok_file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "generation_config.json",
    ]:
        src = model_dir / tok_file
        if src.exists():
            shutil.copy2(src, out_dir / tok_file)

    # 1. Zero-RAM Embedding table (FP16 row-major on disk)
    embed_name = "model.embed_tokens.weight"
    embed_path = out_dir / "embed_f16.bin"
    if verbose:
        print("[1/4] Streaming embed_tokens -> embed_f16.bin (zero-RAM disk lookup)...")
    with open(embed_path, "wb") as ef:
        for _, chunk in ckpt.iter_tensor_rows_f32(embed_name, row_chunk=2048):
            ef.write(np.ascontiguousarray(chunk, dtype=np.float16).tobytes())

    # 2. Streamed Q4_0 LM Head (read in row chunks so peak RAM stays tiny)
    lm_head_name = "lm_head.weight" if ckpt.has_tensor("lm_head.weight") else embed_name
    if lm_head_name == embed_name:
        tie_embeddings = True
    lm_head_path = out_dir / "lm_head_q4.bin"
    if verbose:
        print(f"[2/4] Streaming {lm_head_name} -> lm_head_q4.bin (Q4_0)...")
    with open(lm_head_path, "wb") as lf:
        for _, chunk in ckpt.iter_tensor_rows_f32(lm_head_name, row_chunk=2048):
            lf.write(quantize_q4_0(chunk))

    # 3. Hot-Attention + All Norms -> hot_attention.bin (RAM-resident at inference)
    hot_path = out_dir / "hot_attention.bin"
    if verbose:
        print("[3/4] Packing Hot-Attention (all layers Q4_0) + Norms -> hot_attention.bin...")

    hot_offsets: Dict = {"layers": []}
    with open(hot_path, "wb") as hf:
        final_norm = ckpt.read_tensor_f32("model.norm.weight").astype(np.float32)
        hot_offsets["final_norm"] = hf.tell()
        hf.write(np.ascontiguousarray(final_norm, dtype=np.float32).tobytes())

        for l in range(num_layers):
            prefix = f"model.layers.{l}"
            l_meta: Dict[str, int] = {}

            for norm_key, tensor_key in [
                ("input_norm", f"{prefix}.input_layernorm.weight"),
                ("post_norm", f"{prefix}.post_attention_layernorm.weight"),
            ]:
                arr = ckpt.read_tensor_f32(tensor_key).astype(np.float32)
                l_meta[norm_key] = hf.tell()
                hf.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

            # Qwen3 QK-Norm (optional fallback to ones if absent)
            for qk_key, tensor_key in [
                ("q_norm", f"{prefix}.self_attn.q_norm.weight"),
                ("k_norm", f"{prefix}.self_attn.k_norm.weight"),
            ]:
                if ckpt.has_tensor(tensor_key):
                    arr = ckpt.read_tensor_f32(tensor_key).astype(np.float32)
                    has_qk = True
                else:
                    arr = np.ones((head_dim,), dtype=np.float32)
                    has_qk = False
                l_meta[qk_key] = hf.tell()
                l_meta[f"has_{qk_key}"] = int(has_qk)
                hf.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

            for proj_key, tensor_key in [
                ("q_proj", f"{prefix}.self_attn.q_proj.weight"),
                ("k_proj", f"{prefix}.self_attn.k_proj.weight"),
                ("v_proj", f"{prefix}.self_attn.v_proj.weight"),
                ("o_proj", f"{prefix}.self_attn.o_proj.weight"),
            ]:
                mat = ckpt.read_tensor_f32(tensor_key)
                l_meta[proj_key] = hf.tell()
                hf.write(quantize_q4_0(mat))
                del mat

            hot_offsets["layers"].append(l_meta)
            if verbose and ((l + 1) % 6 == 0 or l == num_layers - 1):
                print(f"    Hot-Attention packed: {l + 1}/{num_layers} layers")

    # 4. Cold-Streamed MLP layers with Column-Tiled down_proj -> layers/mlp_XX.bin
    if verbose:
        print("[4/4] Sharding & Column-Tiling Cold MLP layers -> layers/mlp_XX.bin...")

    mlp_layers_meta: List[Dict] = []
    for l in range(num_layers):
        prefix = f"model.layers.{l}.mlp"
        qtype = _select_mlp_qtype(l, num_layers, profile)
        shard_rel = f"layers/mlp_{l:02d}.bin"
        shard_path = out_dir / shard_rel

        # Optional Exact SwiGLU Permutation Symmetry: sort neurons by descending activation energy!
        # Permuting gate rows, up rows, and down cols by the same permutation is mathematically exact.
        perm: Optional[np.ndarray] = None
        if neuron_stats is not None:
            perm = np.argsort(-neuron_stats[l], kind="stable")

        with open(shard_path, "wb") as mf:
            # gate_proj: [intermediate_size, hidden_size]
            gate_offset = mf.tell()
            gate = ckpt.read_tensor_f32(f"{prefix}.gate_proj.weight")
            if perm is not None:
                gate = np.ascontiguousarray(gate[perm])
            gate_bytes = quantize_matrix(gate, qtype)
            mf.write(gate_bytes)
            gate_nbytes = len(gate_bytes)
            del gate, gate_bytes

            # up_proj: [intermediate_size, hidden_size]
            up_offset = mf.tell()
            up = ckpt.read_tensor_f32(f"{prefix}.up_proj.weight")
            if perm is not None:
                up = np.ascontiguousarray(up[perm])
            up_bytes = quantize_matrix(up, qtype)
            mf.write(up_bytes)
            up_nbytes = len(up_bytes)
            del up, up_bytes

            # down_proj: [hidden_size, intermediate_size] -> column-tiled [num_tiles, hidden_size, tile_size]
            down_offset = mf.tell()
            down = ckpt.read_tensor_f32(f"{prefix}.down_proj.weight")
            if perm is not None:
                down = np.ascontiguousarray(down[:, perm])
            tile_bytes_expected = hidden_size * (tile_size // GROUP_SIZE) * bytes_per_block(qtype)
            for t in range(num_tiles):
                c0 = t * tile_size
                c1 = c0 + tile_size
                sub = np.ascontiguousarray(down[:, c0:c1])
                tb = quantize_matrix(sub, qtype)
                assert len(tb) == tile_bytes_expected
                mf.write(tb)
            del down

        gc.collect()
        mlp_layers_meta.append(
            {
                "layer": l,
                "file": shard_rel,
                "qtype": qtype,
                "gate_offset": gate_offset,
                "gate_bytes": gate_nbytes,
                "up_offset": up_offset,
                "up_bytes": up_nbytes,
                "down_offset": down_offset,
                "tile_bytes": tile_bytes_expected,
            }
        )
        if verbose and ((l + 1) % 6 == 0 or l == num_layers - 1):
            qt_name = "Q4_0" if qtype == QTYPE_Q4_0 else "Q2_A"
            print(f"    MLP sharded: {l + 1}/{num_layers} layers (last={qt_name}, tile={tile_bytes_expected // 1024} KB)")

    manifest = {
        "format": "bilgeshard-v1",
        "model_type": cfg.get("model_type", "qwen3"),
        "profile": profile,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": rms_norm_eps,
        "rope_theta": rope_theta,
        "max_position_embeddings": max_pos,
        "tie_word_embeddings": tie_embeddings,
        "bos_token_id": cfg.get("bos_token_id"),
        "eos_token_id": cfg.get("eos_token_id"),
        "tile_size": tile_size,
        "num_tiles": num_tiles,
        "hot_neuron_packed": neuron_stats is not None,
        "files": {
            "hot_attention": "hot_attention.bin",
            "embed_f16": "embed_f16.bin",
            "lm_head_q4": "lm_head_q4.bin",
        },
        "hot_offsets": hot_offsets,
        "mlp_layers": mlp_layers_meta,
    }

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    elapsed = time.perf_counter() - t0
    total_disk = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    hot_disk = hot_path.stat().st_size
    if verbose:
        print(
            f"[BilgeShard Converter] Done in {elapsed:.1f}s! "
            f"Total shard size: {total_disk / (1024**2):.1f} MB "
            f"(Hot-Attention RAM footprint: {hot_disk / (1024**2):.1f} MB)"
        )
    return out_dir
