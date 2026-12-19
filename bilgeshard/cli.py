"""Unified CLI for BilgeShard: convert, inspect, generate, batch, and bench."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .converter import convert_hf_to_bshard
from .queue_runner import run_batch_queue
from .runtime import BS_LOGITS_ALL, BilgeShardEngine
from .web_app import serve_studio


def cmd_convert(args: argparse.Namespace) -> None:
    convert_hf_to_bshard(
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        profile=args.profile,
        tile_size=args.tile_size,
        neuron_stats_path=args.neuron_stats,
        verbose=True,
    )


def cmd_calibrate(args: argparse.Namespace) -> None:
    texts = [line.strip() for line in Path(args.corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    with BilgeShardEngine(args.bshard_dir, max_seq_len=512, max_slots=1, mode="balanced", mlp_keep_ratio=1.0) as eng:
        stats = eng.collect_neuron_stats(texts, chunk_size=64)
    np.save(args.output, stats)
    print(f"[BilgeShard Calibrate] Saved neuron activation stats {stats.shape} -> {args.output}")


def cmd_serve(args: argparse.Namespace) -> None:
    serve_studio(
        bshard_dir=args.bshard_dir,
        host=args.host,
        port=args.port,
        mode=args.mode,
        keep_ratio=args.keep_ratio,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_slots=args.max_slots,
    )


def cmd_inspect(args: argparse.Namespace) -> None:
    bdir = Path(args.bshard_dir)
    with open(bdir / "manifest.json", "r", encoding="utf-8") as f:
        m = json.load(f)

    hot_mb = (bdir / m["files"]["hot_attention"]).stat().st_size / (1024**2)
    emb_mb = (bdir / m["files"]["embed_f16"]).stat().st_size / (1024**2)
    lm_mb = (bdir / m["files"]["lm_head_q4"]).stat().st_size / (1024**2)
    mlp_mb = sum((bdir / l["file"]).stat().st_size for l in m["mlp_layers"]) / (1024**2)

    q4_cnt = sum(1 for l in m["mlp_layers"] if l["qtype"] == 1)
    q2_cnt = sum(1 for l in m["mlp_layers"] if l["qtype"] == 2)

    print(f"=== BilgeShard Inspect: {bdir} ===")
    print(f"Model Type      : {m['model_type']} (profile={m['profile']})")
    print(
        f"Geometry        : layers={m['num_hidden_layers']} hidden={m['hidden_size']} "
        f"inter={m['intermediate_size']} heads={m['num_attention_heads']}/{m['num_key_value_heads']} "
        f"head_dim={m['head_dim']} vocab={m['vocab_size']}"
    )
    print(f"MLP Quant Split : Q4_0={q4_cnt} layers | Q2_A={q2_cnt} layers | tiles={m['num_tiles']}x{m['tile_size']} | hot_packed={m.get('hot_neuron_packed', False)}")
    print(f"Hot-Attention   : {hot_mb:.1f} MB (RAM-resident)")
    print(f"Embed (Zero-RAM): {emb_mb:.1f} MB (disk row lookup, 8 KB/token)")
    print(f"LM Head (Q4)    : {lm_mb:.1f} MB (streamed in 4096-row chunks)")
    print(f"Cold MLP Shards : {mlp_mb:.1f} MB (double-buffered + sparse tile skipping)")
    print(f"Total Disk Size : {hot_mb + emb_mb + lm_mb + mlp_mb:.1f} MB")


def cmd_generate(args: argparse.Namespace) -> None:
    with BilgeShardEngine(
        bshard_dir=args.bshard_dir,
        max_seq_len=args.max_seq_len,
        max_slots=1,
        mode=args.mode,
        n_threads=args.threads,
        mlp_keep_ratio=args.keep_ratio,
        enable_prefetch=not args.no_prefetch,
        enable_nocache=not args.allow_cache,
    ) as eng:
        if not eng.tokenizer.is_hf_loaded:
            print(
                "[Uyarı] `tokenizers` paketi kurulu değil veya tokenizer.json yok; "
                "gerçek Türkçe metinler için `pip3 install tokenizers` kurun.",
                file=sys.stderr,
            )

        print(f"[Prompt] {args.prompt}")
        print("[Output] ", end="", flush=True)
        t0 = time.perf_counter()

        def on_tok(piece: str, _tel) -> None:
            print(piece, end="", flush=True)

        _, gen_ids = eng.generate(
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            stream_cb=on_tok,
        )
        dt = time.perf_counter() - t0
        tel = eng.telemetry()
        print("\n")
        print(
            f"[Telemetry] tokens={len(gen_ids)} | elapsed={dt:.2f}s ({len(gen_ids)/max(dt,1e-6):.2f} tok/s) | "
            f"RSS={tel.rss_mb:.1f} MB (Hot={tel.hot_ram_mb:.1f} KV={tel.kv_ram_mb:.1f} Buf={tel.stream_buf_mb:.1f}) | "
            f"down_saved={tel.down_saved_pct:.1f}% | last_io={tel.io_ms:.1f}ms compute={tel.compute_ms:.1f}ms pause={tel.pause_ms:.1f}ms"
        )


def cmd_batch(args: argparse.Namespace) -> None:
    res = run_batch_queue(
        bshard_dir=args.bshard_dir,
        input_jsonl=args.input,
        output_jsonl=args.output,
        batch_size=args.batch_size,
        default_max_tokens=args.max_tokens,
        temperature=args.temperature,
        mlp_keep_ratio=args.keep_ratio,
        mode=args.mode,
        max_seq_len=args.max_seq_len,
    )
    print(f"[Done] {res}")


def cmd_bench(args: argparse.Namespace) -> None:
    ratios = [float(x) for x in args.keep_ratios.split(",")]
    batches = [int(x) for x in args.batch_sizes.split(",")]
    max_b = max(batches)

    print(
        f"{'Batch':>5} | {'KeepRatio':>9} | {'Step(ms)':>9} | {'IO(ms)':>8} | "
        f"{'Comp(ms)':>9} | {'Tok/s':>7} | {'Read(MB)':>8} | {'DownSaved':>9} | {'RSS(MB)':>8}"
    )
    print("-" * 92)

    with BilgeShardEngine(
        bshard_dir=args.bshard_dir,
        max_seq_len=256,
        max_slots=max_b,
        mode=args.mode,
        n_threads=args.threads,
        mlp_keep_ratio=1.0,
    ) as eng:
        for b in batches:
            for r in ratios:
                eng.mlp_keep_ratio = r
                eng.reset_kv(-1)
                toks = [1 + i for i in range(b)]
                slots = list(range(b))
                # Warmup step (pos 0)
                eng.forward_batch(toks, [0] * b, slots, logits_mode=BS_LOGITS_ALL)
                # Timed decode steps (pos 1..steps)
                step_ms, io_ms, comp_ms, bytes_read = 0.0, 0.0, 0.0, 0
                down_saved = 0.0
                rss_mb = 0.0
                for s in range(1, args.steps + 1):
                    eng.forward_batch(toks, [s] * b, slots, logits_mode=BS_LOGITS_ALL)
                    tel = eng.telemetry()
                    step_ms += tel.step_ms
                    io_ms += tel.io_ms
                    comp_ms += tel.compute_ms
                    bytes_read += tel.bytes_read
                    down_saved = tel.down_saved_pct
                    rss_mb = tel.rss_mb

                avg_step = step_ms / args.steps
                avg_io = io_ms / args.steps
                avg_comp = comp_ms / args.steps
                avg_mb = (bytes_read / args.steps) / (1024**2)
                tok_s = (b * 1000.0) / max(avg_step, 1e-6)
                print(
                    f"{b:>5} | {r:>9.2f} | {avg_step:>9.1f} | {avg_io:>8.1f} | "
                    f"{avg_comp:>9.1f} | {tok_s:>7.2f} | {avg_mb:>8.2f} | {down_saved:>8.1f}% | {rss_mb:>8.1f}"
                )


def main() -> None:
    p = argparse.ArgumentParser(prog="bilgeshard", description="BilgeShard M2 CPU Sharded Inference Engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("convert", help="Convert HF Bilge-9B / Qwen3 safetensors to .bshard")
    pc.add_argument("model_dir")
    pc.add_argument("out_dir")
    pc.add_argument("--profile", choices=["q4_all", "mixed_q4_q2", "q2_mlp"], default="mixed_q4_q2")
    pc.add_argument("--tile-size", type=int, default=64)
    pc.add_argument("--neuron-stats", default=None, help="Optional .npy neuron stats for Exact Permutation Hot-Neuron Packing")
    pc.set_defaults(func=cmd_convert)

    pcal = sub.add_parser("calibrate", help="Collect per-layer SwiGLU neuron energies for Hot-Neuron Packing")
    pcal.add_argument("bshard_dir")
    pcal.add_argument("--corpus", required=True, help="Text file with Turkish calibration lines")
    pcal.add_argument("--output", required=True, help="Output .npy stats path")
    pcal.set_defaults(func=cmd_calibrate)

    ps = sub.add_parser("serve", help="Launch BilgeShard Studio web UI & background micro-batch worker")
    ps.add_argument("bshard_dir")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8765)
    ps.add_argument("--mode", choices=["whisper", "cool", "balanced", "perf"], default="cool")
    ps.add_argument("--keep-ratio", type=float, default=0.5)
    ps.add_argument("--batch-size", type=int, default=4)
    ps.add_argument("--max-seq-len", type=int, default=512)
    ps.add_argument("--max-slots", type=int, default=4)
    ps.set_defaults(func=cmd_serve)

    pi = sub.add_parser("inspect", help="Inspect a .bshard directory")
    pi.add_argument("bshard_dir")
    pi.set_defaults(func=cmd_inspect)

    pg = sub.add_parser("generate", help="Run single-prompt text completion")
    pg.add_argument("bshard_dir")
    pg.add_argument("--prompt", required=True)
    pg.add_argument("--max-tokens", type=int, default=64)
    pg.add_argument("--temperature", type=float, default=0.0)
    pg.add_argument("--top-k", type=int, default=40)
    pg.add_argument("--top-p", type=float, default=0.9)
    pg.add_argument("--repetition-penalty", type=float, default=1.0)
    pg.add_argument("--keep-ratio", type=float, default=0.5)
    pg.add_argument("--mode", choices=["whisper", "cool", "balanced", "perf"], default="cool")
    pg.add_argument("--threads", type=int, default=None)
    pg.add_argument("--max-seq-len", type=int, default=2048)
    pg.add_argument("--no-prefetch", action="store_true")
    pg.add_argument("--allow-cache", action="store_true")
    pg.set_defaults(func=cmd_generate)

    pb = sub.add_parser("batch", help="Process a JSONL background job queue in micro-batches")
    pb.add_argument("bshard_dir")
    pb.add_argument("--input", required=True)
    pb.add_argument("--output", required=True)
    pb.add_argument("--batch-size", type=int, default=4)
    pb.add_argument("--max-tokens", type=int, default=128)
    pb.add_argument("--temperature", type=float, default=0.0)
    pb.add_argument("--keep-ratio", type=float, default=0.5)
    pb.add_argument("--mode", choices=["whisper", "cool", "balanced", "perf"], default="cool")
    pb.add_argument("--max-seq-len", type=int, default=2048)
    pb.set_defaults(func=cmd_batch)

    pm = sub.add_parser("bench", help="Benchmark keep_ratio and micro-batch throughput/IO/RAM")
    pm.add_argument("bshard_dir")
    pm.add_argument("--keep-ratios", default="1.0,0.7,0.5,0.35")
    pm.add_argument("--batch-sizes", default="1,4")
    pm.add_argument("--steps", type=int, default=5)
    pm.add_argument("--mode", choices=["whisper", "cool", "balanced", "perf"], default="cool")
    pm.add_argument("--threads", type=int, default=None)
    pm.set_defaults(func=cmd_bench)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
