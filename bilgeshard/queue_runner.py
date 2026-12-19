"""Resumable micro-batched background job queue for cool M2 Air execution."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

from .governor import CoolMode
from .runtime import BilgeShardEngine


def run_batch_queue(
    bshard_dir: str | Path,
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    batch_size: int = 4,
    default_max_tokens: int = 128,
    temperature: float = 0.0,
    mlp_keep_ratio: float = 0.5,
    mode: CoolMode = "cool",
    max_seq_len: int = 2048,
) -> Dict:
    """Process a JSONL prompt queue in micro-batches, writing results crash-safely."""
    input_path = Path(input_jsonl)
    output_path = Path(output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load already-completed job IDs for resumability
    done_ids = set()
    if output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if "id" in rec:
                        done_ids.add(rec["id"])
                except json.JSONDecodeError:
                    pass

    pending: List[Dict] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            job = json.loads(line)
            job_id = job.get("id", f"job_{idx}")
            if job_id in done_ids:
                continue
            job["id"] = job_id
            pending.append(job)

    if not pending:
        print("[BilgeShard Queue] All jobs already completed.")
        return {"processed": 0, "skipped": len(done_ids)}

    print(
        f"[BilgeShard Queue] Processing {len(pending)} jobs (skipped {len(done_ids)}) | "
        f"batch={batch_size} | keep_ratio={mlp_keep_ratio} | mode={mode}"
    )

    t0 = time.perf_counter()
    processed = 0
    with BilgeShardEngine(
        bshard_dir=bshard_dir,
        max_seq_len=max_seq_len,
        max_slots=batch_size,
        mode=mode,
        mlp_keep_ratio=mlp_keep_ratio,
    ) as engine:
        with open(output_path, "a", encoding="utf-8") as out_f:
            for i in range(0, len(pending), batch_size):
                chunk = pending[i : i + batch_size]
                prompts = [j["prompt"] for j in chunk]
                max_toks = max(int(j.get("max_tokens", default_max_tokens)) for j in chunk)

                bt0 = time.perf_counter()
                outputs = engine.generate_batch(
                    prompts=prompts,
                    max_new_tokens=max_toks,
                    temperature=temperature,
                )
                bt1 = time.perf_counter()
                tel = engine.telemetry()

                for job, text in zip(chunk, outputs):
                    rec = {
                        "id": job["id"],
                        "prompt": job["prompt"],
                        "output": text,
                        "meta": {
                            "batch_size": len(chunk),
                            "batch_elapsed_s": round(bt1 - bt0, 2),
                            "rss_mb": round(tel.rss_mb, 1),
                            "down_saved_pct": round(tel.down_saved_pct, 1),
                        },
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                processed += len(chunk)
                print(
                    f"  -> Completed {processed}/{len(pending)} | "
                    f"RSS={tel.rss_mb:.0f} MB | down_saved={tel.down_saved_pct:.0f}% | "
                    f"batch_time={bt1 - bt0:.1f}s"
                )

    elapsed = time.perf_counter() - t0
    return {"processed": processed, "skipped": len(done_ids), "elapsed_s": round(elapsed, 2)}
