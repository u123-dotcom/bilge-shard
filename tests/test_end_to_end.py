"""End-to-end verification suite for BilgeShard:
1. Exact FP32 NumPy Qwen3 reference vs C++ NEON Q4_0 and Mixed Q4/Q2
2. Prefetch ON vs OFF bit-level determinism
3. Single-step vs Chunked Prefill vs Multi-Slot Micro-Batch exactness
4. Experimental SwiGLU Activation-Guided Sparse Tile Skipping ablation
5. Resumable JSONL Background Queue test
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bilgeshard.converter import (
    QTYPE_Q2_A,
    QTYPE_Q4_0,
    convert_hf_to_bshard,
    quantize_q2_a,
    quantize_q4_0,
)
from bilgeshard.queue_runner import run_batch_queue
from bilgeshard.runtime import BS_LOGITS_ALL, BS_LOGITS_LAST, BilgeShardEngine
from bilgeshard.safetensors_stream import SafetensorsCheckpoint
from tests.make_mock_bilge import make_mock_bilge_checkpoint


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


def dequant_q4_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    nb = rows * (cols // 32)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    scales = arr[:, :2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    qs = arr[:, 2:]
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    return (np.concatenate([lo, hi], axis=1).astype(np.float32) * scales).reshape(rows, cols)


def dequant_q2_a(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    rows, cols = shape
    nb = rows * (cols // 32)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 12)
    scales = arr[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    wmin = arr[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(nb, 1)
    qs = arr[:, 4:12]
    q0 = (qs & 0x03).astype(np.float32)
    q1 = ((qs >> 2) & 0x03).astype(np.float32)
    q2 = ((qs >> 4) & 0x03).astype(np.float32)
    q3 = ((qs >> 6) & 0x03).astype(np.float32)
    return (wmin + np.concatenate([q0, q1, q2, q3], axis=1) * scales).reshape(rows, cols)


def reference_qwen3_forward(hf_dir: Path, token_ids: list[int], quant_mode: str = "fp32") -> np.ndarray:
    """Pure NumPy reference implementation of Qwen3ForCausalLM (FP32, Q4_0, or mixed_q4_q2)."""
    ckpt = SafetensorsCheckpoint(hf_dir, use_nocache=False)
    cfg = ckpt.config
    L = cfg["num_hidden_layers"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    kv_mul = n_heads // n_kv

    def load_w(name: str, qtype: int | None = None) -> np.ndarray:
        w = ckpt.read_tensor_f32(name)
        if quant_mode == "fp32" or qtype is None:
            return w
        if qtype == QTYPE_Q4_0:
            return dequant_q4_0(quantize_q4_0(w), w.shape)
        return dequant_q2_a(quantize_q2_a(w), w.shape)

    def mlp_qtype(layer_idx: int) -> int | None:
        if quant_mode == "fp32":
            return None
        if quant_mode == "q4_all":
            return QTYPE_Q4_0
        edge = min(2, L // 4)
        return QTYPE_Q4_0 if (layer_idx < edge or layer_idx >= L - edge) else QTYPE_Q2_A

    def rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return (x / rms) * w

    def rope_neox(x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        half = hd // 2
        freqs = 1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float32) / hd))
        angles = positions[:, None] * freqs[None, :]
        c = np.cos(angles)[:, None, :]
        s = np.sin(angles)[:, None, :]
        x0 = x[..., :half]
        x1 = x[..., half:]
        return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)

    emb = ckpt.read_tensor_f32("model.embed_tokens.weight")
    if quant_mode != "fp32":
        emb = emb.astype(np.float16).astype(np.float32)
    x = emb[token_ids].copy()
    T = len(token_ids)
    positions = np.arange(T, dtype=np.float32)
    attn_q = None if quant_mode == "fp32" else QTYPE_Q4_0

    for l in range(L):
        p = f"model.layers.{l}"
        h = rmsnorm(x, ckpt.read_tensor_f32(f"{p}.input_layernorm.weight"))
        q = (h @ load_w(f"{p}.self_attn.q_proj.weight", attn_q).T).reshape(T, n_heads, hd)
        k = (h @ load_w(f"{p}.self_attn.k_proj.weight", attn_q).T).reshape(T, n_kv, hd)
        v = (h @ load_w(f"{p}.self_attn.v_proj.weight", attn_q).T).reshape(T, n_kv, hd)

        q = rmsnorm(q, ckpt.read_tensor_f32(f"{p}.self_attn.q_norm.weight"))
        k = rmsnorm(k, ckpt.read_tensor_f32(f"{p}.self_attn.k_norm.weight"))
        q = rope_neox(q, positions)
        k = rope_neox(k, positions)

        attn_out = np.zeros_like(q)
        for head in range(n_heads):
            kv_h = head // kv_mul
            scores = (q[:, head, :] @ k[:, kv_h, :].T) / np.sqrt(hd)
            mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), k=1)
            scores = scores + mask
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out[:, head, :] = probs @ v[:, kv_h, :]

        o = attn_out.reshape(T, -1) @ load_w(f"{p}.self_attn.o_proj.weight", attn_q).T
        x = x + o

        mq = mlp_qtype(l)
        h2 = rmsnorm(x, ckpt.read_tensor_f32(f"{p}.post_attention_layernorm.weight"))
        gate = h2 @ load_w(f"{p}.mlp.gate_proj.weight", mq).T
        up = h2 @ load_w(f"{p}.mlp.up_proj.weight", mq).T
        silu_gate = gate / (1.0 + np.exp(-gate))
        mlp_out = (silu_gate * up) @ load_w(f"{p}.mlp.down_proj.weight", mq).T
        x = x + mlp_out

    x = rmsnorm(x, ckpt.read_tensor_f32("model.norm.weight"))
    logits = x @ load_w("lm_head.weight", attn_q).T
    return logits


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory(prefix="bilgeshard_test_") as tmp:
        tmp_path = Path(tmp)
        hf_dir = make_mock_bilge_checkpoint(tmp_path / "mock_hf")
        tokens = [17, 42, 105, 7, 303, 88]

        print("1) Computing pure NumPy Qwen3 references (FP32, Q4_0, Mixed Q4/Q2_A)...")
        ref_fp32 = reference_qwen3_forward(hf_dir, tokens, quant_mode="fp32")
        ref_q4 = reference_qwen3_forward(hf_dir, tokens, quant_mode="q4_all")
        ref_mix = reference_qwen3_forward(hf_dir, tokens, quant_mode="mixed_q4_q2")

        # --- Test 1: Q4_0 C++ NEON kernel exactness vs Python Q4_0 ref (+ FP32 sanity) ---
        bshard_q4 = convert_hf_to_bshard(hf_dir, tmp_path / "bshard_q4", profile="q4_all", tile_size=64, verbose=False)
        with BilgeShardEngine(bshard_q4, max_seq_len=64, max_slots=4, mode="perf", mlp_keep_ratio=1.0) as eng:
            seq_logits = []
            for pos, tok in enumerate(tokens):
                lg = eng.forward_batch([tok], [pos], [0], logits_mode=BS_LOGITS_LAST)
                assert lg is not None
                seq_logits.append(lg.copy())
            seq_logits = np.stack(seq_logits, axis=0)
            sim_q4_exact = cosine_sim(ref_q4[-1], seq_logits[-1])
            sim_q4_fp32 = cosine_sim(ref_fp32[-1], seq_logits[-1])
            top1_q4 = int(np.argmax(ref_q4[-1])) == int(np.argmax(seq_logits[-1]))
            print(
                f"[PASS] Test 1 (Q4_0 C++ NEON): exact_q4_cosine={sim_q4_exact:.6f} "
                f"(top1={top1_q4}), fp32_cosine={sim_q4_fp32:.5f}"
            )
            assert sim_q4_exact > 0.998, f"Q4_0 NEON kernel mismatch: {sim_q4_exact}"
            assert top1_q4

            # --- Test 2: Prefetch ON vs OFF exact determinism ---
            eng.enable_prefetch = False
            eng.reset_kv(0)
            nopref_logits = eng.prefill(tokens, slot_id=0, chunk_size=len(tokens))
            eng.enable_prefetch = True
            eng.reset_kv(0)
            pref_logits = eng.prefill(tokens, slot_id=0, chunk_size=len(tokens))
            max_diff_pref = float(np.max(np.abs(nopref_logits - pref_logits)))
            print(f"[PASS] Test 2 (Double-Buffered Prefetch Determinism): max_abs_diff={max_diff_pref:.2e}")
            assert max_diff_pref == 0.0

            # --- Test 3: Chunked Prefill & Multi-Slot Micro-Batch consistency ---
            max_diff_chunk = float(np.max(np.abs(seq_logits[-1] - pref_logits)))
            print(f"[PASS] Test 3a (Seq vs Chunked Prefill): max_abs_diff={max_diff_chunk:.2e}")
            assert max_diff_chunk < 1e-5

            eng.reset_kv(-1)
            for pos, tok in enumerate(tokens):
                blg = eng.forward_batch([tok, tok, tok], [pos, pos, pos], [0, 1, 2], logits_mode=BS_LOGITS_ALL)
                assert blg is not None
            max_diff_batch = float(np.max(np.abs(blg[0] - seq_logits[-1])))
            max_diff_slots = float(np.max(np.abs(blg[0] - blg[2])))
            print(f"[PASS] Test 3b (3-Slot Micro-Batch Exactness): diff_vs_seq={max_diff_batch:.2e}, diff_slots={max_diff_slots:.2e}")
            assert max_diff_batch < 1e-5 and max_diff_slots == 0.0

        # --- Test 4: Mixed Q4/Q2_A C++ NEON kernel exactness vs Python Q2_A ref ---
        bshard_mix = convert_hf_to_bshard(hf_dir, tmp_path / "bshard_mix", profile="mixed_q4_q2", tile_size=64, verbose=False)
        with BilgeShardEngine(bshard_mix, max_seq_len=64, max_slots=2, mode="perf", mlp_keep_ratio=1.0) as eng:
            mix_logits = eng.prefill(tokens, slot_id=0, chunk_size=4)
            sim_mix_exact = cosine_sim(ref_mix[-1], mix_logits)
            top1_mix = int(np.argmax(ref_mix[-1])) == int(np.argmax(mix_logits))
            print(f"[PASS] Test 4 (Mixed Q4/Q2_A C++ NEON): exact_q2a_cosine={sim_mix_exact:.6f} (top1={top1_mix})")
            assert sim_mix_exact > 0.998, f"Q2_A NEON kernel mismatch: {sim_mix_exact}"
            assert top1_mix

            # --- Test 5: Experimental SwiGLU Sparse Tile Skipping Sweep ---
            print("\n--- Test 5: SwiGLU Activation-Guided Sparse down_proj Ablation ---")
            print(f"{'KeepRatio':>9} | {'CosineVsDense':>13} | {'DownDiskSaved':>13} | {'TilesUsed':>10} | {'RSS(MB)':>8}")
            for ratio in [1.0, 0.7, 0.5, 0.35]:
                eng.mlp_keep_ratio = ratio
                eng.reset_kv(0)
                sp_logits = eng.prefill(tokens, slot_id=0, chunk_size=len(tokens))
                tel = eng.telemetry()
                cs = cosine_sim(mix_logits, sp_logits)
                print(
                    f"{ratio:>9.2f} | {cs:>13.5f} | {tel.down_saved_pct:>12.1f}% | "
                    f"{tel.tiles_used:>4}/{tel.tiles_total:<5} | {tel.rss_mb:>8.1f}"
                )
                if ratio < 1.0:
                    assert tel.down_saved_pct > 20.0, "Sparse tile skipping did not save disk reads!"

        # --- Test 6: Resumable Background JSONL Queue ---
        in_jsonl = tmp_path / "jobs.jsonl"
        out_jsonl = tmp_path / "out.jsonl"
        jobs = [{"id": f"j{i}", "prompt": f"Test prompt {i}", "max_tokens": 4} for i in range(5)]
        with open(in_jsonl, "w", encoding="utf-8") as f:
            for j in jobs:
                f.write(json.dumps(j) + "\n")

        res1 = run_batch_queue(bshard_mix, in_jsonl, out_jsonl, batch_size=2, mlp_keep_ratio=0.5, mode="cool")
        assert res1["processed"] == 5
        res2 = run_batch_queue(bshard_mix, in_jsonl, out_jsonl, batch_size=2, mlp_keep_ratio=0.5, mode="cool")
        assert res2["processed"] == 0 and res2["skipped"] == 5
        print(f"\n[PASS] Test 6 (Resumable Micro-Batch Queue): pass1={res1}, pass2_resume={res2}")

    print("\nALL BILGESHARD TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all_tests()
