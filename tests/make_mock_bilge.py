"""Create a scaled multi-shard BF16 Qwen3ForCausalLM checkpoint matching Bilge-9B-base's exact structure."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from bilgeshard.safetensors_stream import write_safetensors


def make_mock_bilge_checkpoint(
    out_dir: str | Path,
    num_layers: int = 8,
    hidden_size: int = 512,
    intermediate_size: int = 1792,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    vocab_size: int = 2048,
    seed: int = 42,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    scale = 0.04

    shard1: Dict[str, Tuple[str, np.ndarray]] = {}
    shard2: Dict[str, Tuple[str, np.ndarray]] = {}

    def rand_w(shape: Tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def rand_norm(n: int) -> np.ndarray:
        return (1.0 + rng.standard_normal((n,)) * 0.05).astype(np.float32)

    shard1["model.embed_tokens.weight"] = ("BF16", rand_w((vocab_size, hidden_size)))

    split_at = num_layers // 2
    for l in range(num_layers):
        tgt = shard1 if l < split_at else shard2
        p = f"model.layers.{l}"
        tgt[f"{p}.input_layernorm.weight"] = ("BF16", rand_norm(hidden_size))
        tgt[f"{p}.post_attention_layernorm.weight"] = ("BF16", rand_norm(hidden_size))
        tgt[f"{p}.self_attn.q_norm.weight"] = ("BF16", rand_norm(head_dim))
        tgt[f"{p}.self_attn.k_norm.weight"] = ("BF16", rand_norm(head_dim))
        tgt[f"{p}.self_attn.q_proj.weight"] = ("BF16", rand_w((q_dim, hidden_size)))
        tgt[f"{p}.self_attn.k_proj.weight"] = ("BF16", rand_w((kv_dim, hidden_size)))
        tgt[f"{p}.self_attn.v_proj.weight"] = ("BF16", rand_w((kv_dim, hidden_size)))
        tgt[f"{p}.self_attn.o_proj.weight"] = ("BF16", rand_w((hidden_size, q_dim)))
        # Give gate_proj mildly spiky distribution so SwiGLU activation sparsity is realistic
        tgt[f"{p}.mlp.gate_proj.weight"] = ("BF16", rand_w((intermediate_size, hidden_size)))
        tgt[f"{p}.mlp.up_proj.weight"] = ("BF16", rand_w((intermediate_size, hidden_size)))
        tgt[f"{p}.mlp.down_proj.weight"] = ("BF16", rand_w((hidden_size, intermediate_size)))

    shard2["model.norm.weight"] = ("BF16", rand_norm(hidden_size))
    shard2["lm_head.weight"] = ("BF16", rand_w((vocab_size, hidden_size)))

    f1 = "model-00001-of-00002.safetensors"
    f2 = "model-00002-of-00002.safetensors"
    write_safetensors(out_dir / f1, shard1)
    write_safetensors(out_dir / f2, shard2)

    weight_map = {k: f1 for k in shard1}
    weight_map.update({k: f2 for k in shard2})
    with open(out_dir / "model.safetensors.index.json", "w", encoding="utf-8") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

    return out_dir


if __name__ == "__main__":
    p = make_mock_bilge_checkpoint("/tmp/mock_bilge_hf")
    print(f"Created mock Bilge Qwen3 checkpoint at {p}")
