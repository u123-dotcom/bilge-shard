"""Reproducible scientific benchmark suite for BilgeShard on Bilge-9B-base (M2 8GB CPU).

Measures:
  1. Tile=64 Unpacked vs Tile=256 Hot-Neuron Packed vs Mixed Q4/Q2_A Tile=256 Packed
  2. SwiGLU keep_ratio sweep (1.0, 0.7, 0.5, 0.35): pread syscalls, IO ms, Compute ms,
     Read MB, Logit cosine similarity vs Q4 dense reference, and real Turkish outputs.
  3. Micro-batch throughput scaling (batch = 1, 4, 8) and RSS ceiling.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bilgeshard.runtime import BilgeShardEngine


def distribution_metrics(ref_lg: np.ndarray, lg: np.ndarray) -> tuple[float, float, int]:
    """Compute centered Pearson r, KL(P_ref || P_test), and Top-5 overlap (immune to DC logit offset)."""
    r0 = ref_lg.astype(np.float64) - np.mean(ref_lg)
    l0 = lg.astype(np.float64) - np.mean(lg)
    pearson_r = float(np.dot(r0, l0) / (np.linalg.norm(r0) * np.linalg.norm(l0) + 1e-12))

    def _softmax(x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64)
        e = np.exp(x64 - np.max(x64))
        return e / np.sum(e)

    p, q = _softmax(ref_lg), _softmax(lg)
    kl = float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12))))
    t5_r = set(np.argsort(ref_lg)[-5:].tolist())
    t5_l = set(np.argsort(lg)[-5:].tolist())
    return round(pearson_r, 4), round(kl, 4), len(t5_r & t5_l)


def main() -> None:
    shards = {
        "q4_t64_unpacked": ROOT / "shards/bilge9b_q4",
        "q4_t256_packed": ROOT / "shards/bilge9b_q4_t256_packed",
        "mixed_t256_packed": ROOT / "shards/bilge9b_mixed_t256_packed",
    }

    # Unseen Turkish prompt (NOT in calibration set) for fair generalization testing
    eval_prompt = "Modern tıpta genetik mühendisliği uygulamaları sayesinde"
    batch_prompts = [
        "Ankara'nın başkent ilan edilmesinin ardından",
        "Derin öğrenme modellerinde dikkat mekanizması,",
        "Karadeniz bölgesinin iklimi ve coğrafi özellikleri",
        "Açık kaynak yazılımlar küresel teknoloji ekosisteminde",
        "Osmanlı mimarisinin en görkemli eserlerinden biri olan",
        "Uzay araştırmaları son on yılda büyük bir ivme kazanarak",
        "Türkiye'de tarım sektörünün sürdürülebilirliği için",
        "Kriptografi ve bilgi güvenliği modern finans sistemlerinin",
    ]

    results: Dict = {"ablation": [], "batch_scaling": []}

    # First grab Q4 dense reference logits on eval_prompt for exact cosine comparison
    print("=== Computing Q4 Dense Reference Logits on Unseen Turkish Prompt ===")
    with BilgeShardEngine(shards["q4_t64_unpacked"], max_seq_len=256, max_slots=1, mode="balanced", mlp_keep_ratio=1.0) as eng:
        eval_ids = eng.tokenizer.encode(eval_prompt)
        ref_logits = eng.prefill(eval_ids, slot_id=0, chunk_size=32).copy()

    print("\n=== ABLATION: Architecture x KeepRatio (Unseen Turkish Prompt, balanced mode) ===")
    for name, sdir in shards.items():
        with BilgeShardEngine(sdir, max_seq_len=256, max_slots=1, mode="balanced", mlp_keep_ratio=1.0) as eng:
            for kr in [1.0, 0.7, 0.5, 0.35]:
                eng.mlp_keep_ratio = kr
                # 1. Exact next-token distribution metrics vs Q4 dense ref
                lg = eng.prefill(eval_ids, slot_id=0, chunk_size=32)
                pearson_r, kl_div, top5_ov = distribution_metrics(ref_logits, lg)
                top1_match = int(np.argmax(ref_logits)) == int(np.argmax(lg))

                # 2. Generate 12 tokens and collect step telemetry
                t0 = time.perf_counter()
                out_text, gen_ids = eng.generate(eval_prompt, max_new_tokens=12, temperature=0.0)
                dt = time.perf_counter() - t0
                tel = eng.telemetry()

                rec = {
                    "shard": name,
                    "keep_ratio": kr,
                    "tok_per_s": round(len(gen_ids) / max(dt, 1e-6), 3),
                    "io_ms": round(tel.io_ms, 1),
                    "compute_ms": round(tel.compute_ms, 1),
                    "pause_ms": round(tel.pause_ms, 1),
                    "read_mb": round(tel.bytes_read / (1024**2), 1),
                    "down_saved_pct": round(tel.down_saved_pct, 1),
                    "down_pread_calls": int(tel.down_pread_calls),
                    "rss_mb": round(tel.rss_mb, 1),
                    "pearson_r": pearson_r,
                    "kl_div": kl_div,
                    "top5_overlap": top5_ov,
                    "top1_match_vs_q4": top1_match,
                    "output": out_text,
                }
                results["ablation"].append(rec)
                print(
                    f"[{name:17s} | kr={kr:.2f}] {rec['tok_per_s']:.2f} tok/s | "
                    f"IO={rec['io_ms']:6.0f}ms Comp={rec['compute_ms']:5.0f}ms | "
                    f"preads={rec['down_pread_calls']:4d} | Read={rec['read_mb']:6.0f}MB | "
                    f"r={rec['pearson_r']:.4f} KL={rec['kl_div']:.4f} T5={rec['top5_overlap']}/5 | RSS={rec['rss_mb']:.0f}MB"
                )
                print(f"    -> {eval_prompt}{out_text}")

    print("\n=== MICRO-BATCH SCALING: Batch 1 vs 4 vs 8 (q4_t256_packed @ keep=0.50 & mixed_t256_packed @ keep=0.70) ===")
    for name, kr in [("q4_t256_packed", 0.5), ("mixed_t256_packed", 0.7)]:
        with BilgeShardEngine(shards[name], max_seq_len=256, max_slots=8, mode="balanced", mlp_keep_ratio=kr) as eng:
            for bsz in [1, 4, 8]:
                sub = batch_prompts[:bsz]
                t0 = time.perf_counter()
                outs = eng.generate_batch(sub, max_new_tokens=12, temperature=0.0)
                dt = time.perf_counter() - t0
                tel = eng.telemetry()
                total_toks = bsz * 12
                rec = {
                    "shard": name,
                    "keep_ratio": kr,
                    "batch_size": bsz,
                    "total_tokens": total_toks,
                    "elapsed_s": round(dt, 2),
                    "tok_per_s": round(total_toks / max(dt, 1e-6), 2),
                    "io_ms": round(tel.io_ms, 1),
                    "compute_ms": round(tel.compute_ms, 1),
                    "down_pread_calls": int(tel.down_pread_calls),
                    "rss_mb": round(tel.rss_mb, 1),
                    "sample_outputs": [f"{p}{o}" for p, o in zip(sub[:2], outs[:2])],
                }
                results["batch_scaling"].append(rec)
                print(
                    f"[{name:17s} | kr={kr:.2f} | B={bsz}] {rec['tok_per_s']:5.2f} tok/s "
                    f"({total_toks} tok / {dt:.1f}s) | IO={rec['io_ms']:5.0f}ms Comp={rec['compute_ms']:5.0f}ms | "
                    f"preads={rec['down_pread_calls']:3d} | RSS={rec['rss_mb']:.0f}MB"
                )

    out_path = ROOT / "REPORTS" / "bench_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()
