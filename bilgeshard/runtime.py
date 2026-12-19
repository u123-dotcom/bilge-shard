"""Python runtime & Bilge Tokenizer bridge wrapping libbilgeshard.dylib."""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .governor import CoolMode, ThermalGovernor

BS_LOGITS_NONE = 0
BS_LOGITS_LAST = 1
BS_LOGITS_ALL = 2


class _BSLayerDesc(ctypes.Structure):
    _fields_ = [
        ("input_norm_off", ctypes.c_uint64),
        ("post_norm_off", ctypes.c_uint64),
        ("q_norm_off", ctypes.c_uint64),
        ("k_norm_off", ctypes.c_uint64),
        ("has_q_norm", ctypes.c_int32),
        ("has_k_norm", ctypes.c_int32),
        ("q_proj_off", ctypes.c_uint64),
        ("k_proj_off", ctypes.c_uint64),
        ("v_proj_off", ctypes.c_uint64),
        ("o_proj_off", ctypes.c_uint64),
        ("mlp_qtype", ctypes.c_int32),
        ("gate_off", ctypes.c_uint64),
        ("gate_bytes", ctypes.c_uint64),
        ("up_off", ctypes.c_uint64),
        ("up_bytes", ctypes.c_uint64),
        ("down_off", ctypes.c_uint64),
        ("tile_bytes", ctypes.c_uint64),
    ]


class _BSModelConfig(ctypes.Structure):
    _fields_ = [
        ("bshard_dir", ctypes.c_char_p),
        ("hidden_size", ctypes.c_int32),
        ("intermediate_size", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("tile_size", ctypes.c_int32),
        ("num_tiles", ctypes.c_int32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("final_norm_off", ctypes.c_uint64),
        ("layers", ctypes.POINTER(_BSLayerDesc)),
    ]


class _BSTelemetry(ctypes.Structure):
    _fields_ = [
        ("last_step_ms", ctypes.c_double),
        ("last_io_ms", ctypes.c_double),
        ("last_compute_ms", ctypes.c_double),
        ("last_pause_ms", ctypes.c_double),
        ("last_bytes_read", ctypes.c_uint64),
        ("last_down_bytes_actual", ctypes.c_uint64),
        ("last_down_bytes_possible", ctypes.c_uint64),
        ("last_tiles_used", ctypes.c_uint64),
        ("last_tiles_total", ctypes.c_uint64),
        ("last_down_pread_calls", ctypes.c_uint64),
        ("hot_ram_bytes", ctypes.c_uint64),
        ("kv_ram_bytes", ctypes.c_uint64),
        ("stream_buf_bytes", ctypes.c_uint64),
        ("rss_bytes", ctypes.c_uint64),
    ]


@dataclass
class StepTelemetry:
    step_ms: float
    io_ms: float
    compute_ms: float
    pause_ms: float
    bytes_read: int
    down_bytes_actual: int
    down_bytes_possible: int
    tiles_used: int
    tiles_total: int
    down_pread_calls: int
    hot_ram_mb: float
    kv_ram_mb: float
    stream_buf_mb: float
    rss_mb: float

    @property
    def down_saved_pct(self) -> float:
        if self.down_bytes_possible <= 0:
            return 0.0
        return 100.0 * (1.0 - self.down_bytes_actual / self.down_bytes_possible)


def _load_dylib() -> ctypes.CDLL:
    repo_root = Path(__file__).resolve().parent.parent
    lib_path = repo_root / "libbilgeshard.dylib"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Compiled library not found at {lib_path}. Run `make` in {repo_root} first."
        )
    lib = ctypes.CDLL(str(lib_path))

    lib.bs_engine_create.argtypes = [
        ctypes.POINTER(_BSModelConfig),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bs_engine_create.restype = ctypes.c_void_p

    lib.bs_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.bs_engine_destroy.restype = None

    lib.bs_engine_reset_kv.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.bs_engine_reset_kv.restype = None

    lib.bs_engine_set_runtime_opts.argtypes = [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bs_engine_set_runtime_opts.restype = None

    lib.bs_engine_forward_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.bs_engine_forward_batch.restype = ctypes.c_int32

    lib.bs_engine_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BSTelemetry)]
    lib.bs_engine_get_telemetry.restype = None

    lib.bs_engine_set_neuron_stats_buf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.bs_engine_set_neuron_stats_buf.restype = None

    return lib


class BilgeTokenizer:
    """Tokenizer bridge supporting Bilge-9B's custom Turkish pre-tokenizer via Hugging Face `tokenizers`."""

    def __init__(self, bshard_dir: Path, vocab_size: int, eos_token_id: Optional[int] = None):
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self._hf_tok = None
        tok_json = bshard_dir / "tokenizer.json"

        if tok_json.exists():
            try:
                from tokenizers import Tokenizer  # type: ignore

                raw_tok = Tokenizer.from_file(str(tok_json))
                self._hf_tok = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
            except ImportError:
                self._hf_tok = None

    @property
    def is_hf_loaded(self) -> bool:
        return self._hf_tok is not None

    def encode(self, text: str) -> List[int]:
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text).ids)
        # Fallback byte-level tokenizer (useful for synthetic test models without tokenizer.json)
        raw = text.encode("utf-8")
        return [b % self.vocab_size for b in raw] or [0]

    def decode(self, ids: Sequence[int]) -> str:
        if self._hf_tok is not None:
            return self._hf_tok.decode(list(ids), skip_special_tokens=True)
        return bytes([int(i) % 256 for i in ids]).decode("utf-8", errors="replace")


def sample_next_token(
    logits: np.ndarray,
    temperature: float = 0.0,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    seen_tokens: Optional[Sequence[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Sample next token ID from logits. Defaults to greedy & repetition_penalty=1.0 (recommended for Bilge-9B)."""
    x = logits.astype(np.float64, copy=True)

    if repetition_penalty != 1.0 and seen_tokens:
        for tid in set(seen_tokens):
            if 0 <= tid < x.shape[0]:
                if x[tid] > 0:
                    x[tid] /= repetition_penalty
                else:
                    x[tid] *= repetition_penalty

    if temperature <= 1e-6:
        return int(np.argmax(x))

    x /= temperature
    if 0 < top_k < x.shape[0]:
        idx = np.argpartition(x, -top_k)[-top_k:]
        mask = np.full(x.shape[0], -np.inf, dtype=np.float64)
        mask[idx] = x[idx]
        x = mask

    x -= np.max(x)
    probs = np.exp(x)
    probs /= np.sum(probs)

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_p = probs[order]
        cdf = np.cumsum(sorted_p)
        cutoff = int(np.searchsorted(cdf, top_p)) + 1
        keep = order[:cutoff]
        p_keep = probs[keep]
        p_keep /= np.sum(p_keep)
        gen = rng if rng is not None else np.random.default_rng()
        return int(gen.choice(keep, p=p_keep))

    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(x.shape[0], p=probs))


class BilgeShardEngine:
    """High-level Python runtime for BilgeShard C++ NEON streaming engine."""

    def __init__(
        self,
        bshard_dir: str | Path,
        max_seq_len: int = 2048,
        max_slots: int = 4,
        mode: CoolMode = "cool",
        n_threads: Optional[int] = None,
        mlp_keep_ratio: float = 1.0,
        enable_prefetch: bool = True,
        enable_nocache: bool = True,
    ):
        self.bshard_dir = Path(bshard_dir)
        manifest_path = self.bshard_dir / "manifest.json"
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.manifest: Dict = json.load(f)

        self.governor = ThermalGovernor(mode=mode)
        self.n_threads = n_threads if n_threads is not None else self.governor.default_threads
        self.mlp_keep_ratio = float(mlp_keep_ratio)
        self.enable_prefetch = bool(enable_prefetch)
        self.enable_nocache = bool(enable_nocache)

        self._lib = _load_dylib()
        self._handle = None
        self._build_native_engine(max_seq_len=max_seq_len, max_slots=max_slots)

        eos = self.manifest.get("eos_token_id")
        if isinstance(eos, list):
            eos = eos[0] if eos else None
        self.tokenizer = BilgeTokenizer(
            self.bshard_dir,
            vocab_size=int(self.manifest["vocab_size"]),
            eos_token_id=eos,
        )

    def _build_native_engine(self, max_seq_len: int, max_slots: int) -> None:
        m = self.manifest
        n_layers = int(m["num_hidden_layers"])
        hot_layers = m["hot_offsets"]["layers"]
        mlp_layers = m["mlp_layers"]

        layer_arr = (_BSLayerDesc * n_layers)()
        for l in range(n_layers):
            hl = hot_layers[l]
            ml = mlp_layers[l]
            layer_arr[l] = _BSLayerDesc(
                input_norm_off=hl["input_norm"],
                post_norm_off=hl["post_norm"],
                q_norm_off=hl["q_norm"],
                k_norm_off=hl["k_norm"],
                has_q_norm=int(hl.get("has_q_norm", 1)),
                has_k_norm=int(hl.get("has_k_norm", 1)),
                q_proj_off=hl["q_proj"],
                k_proj_off=hl["k_proj"],
                v_proj_off=hl["v_proj"],
                o_proj_off=hl["o_proj"],
                mlp_qtype=int(ml["qtype"]),
                gate_off=ml["gate_offset"],
                gate_bytes=ml["gate_bytes"],
                up_off=ml["up_offset"],
                up_bytes=ml["up_bytes"],
                down_off=ml["down_offset"],
                tile_bytes=ml["tile_bytes"],
            )

        dir_bytes = str(self.bshard_dir).encode("utf-8")
        cfg = _BSModelConfig(
            bshard_dir=dir_bytes,
            hidden_size=int(m["hidden_size"]),
            intermediate_size=int(m["intermediate_size"]),
            num_layers=n_layers,
            num_heads=int(m["num_attention_heads"]),
            num_kv_heads=int(m["num_key_value_heads"]),
            head_dim=int(m["head_dim"]),
            vocab_size=int(m["vocab_size"]),
            tile_size=int(m["tile_size"]),
            num_tiles=int(m["num_tiles"]),
            rms_norm_eps=float(m["rms_norm_eps"]),
            rope_theta=float(m["rope_theta"]),
            final_norm_off=int(m["hot_offsets"]["final_norm"]),
            layers=layer_arr,
        )

        handle = self._lib.bs_engine_create(
            ctypes.byref(cfg),
            int(max_seq_len),
            int(max_slots),
            int(self.n_threads),
            int(self.governor.qos_code),
        )
        if not handle:
            raise RuntimeError("Failed to initialize native BilgeShard C++ engine.")
        self._handle = handle
        self.apply_runtime_opts()

    def apply_runtime_opts(self, pause_override_ms: Optional[int] = None) -> None:
        snap = self.governor.poll()
        pause_ms = snap.recommended_pause_ms if pause_override_ms is None else pause_override_ms
        self._lib.bs_engine_set_runtime_opts(
            self._handle,
            ctypes.c_float(self.mlp_keep_ratio),
            ctypes.c_int32(pause_ms),
            ctypes.c_int32(1 if self.enable_prefetch else 0),
            ctypes.c_int32(1 if self.enable_nocache else 0),
        )

    def reset_kv(self, slot_id: int = -1) -> None:
        self._lib.bs_engine_reset_kv(self._handle, ctypes.c_int32(slot_id))

    def forward_batch(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        slot_ids: Sequence[int],
        logits_mode: int = BS_LOGITS_LAST,
    ) -> Optional[np.ndarray]:
        self.apply_runtime_opts()
        B = len(token_ids)
        assert len(positions) == B and len(slot_ids) == B
        vocab = int(self.manifest["vocab_size"])

        tok_arr = np.ascontiguousarray(token_ids, dtype=np.int32)
        pos_arr = np.ascontiguousarray(positions, dtype=np.int32)
        slot_arr = np.ascontiguousarray(slot_ids, dtype=np.int32)

        if logits_mode == BS_LOGITS_NONE:
            out = None
            out_ptr = ctypes.POINTER(ctypes.c_float)()
        elif logits_mode == BS_LOGITS_LAST:
            out = np.empty((vocab,), dtype=np.float32)
            out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            out = np.empty((B, vocab), dtype=np.float32)
            out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        rc = self._lib.bs_engine_forward_batch(
            self._handle,
            tok_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pos_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            slot_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(B),
            ctypes.c_int32(logits_mode),
            out_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"bs_engine_forward_batch failed with code {rc}")
        return out

    def telemetry(self) -> StepTelemetry:
        raw = _BSTelemetry()
        self._lib.bs_engine_get_telemetry(self._handle, ctypes.byref(raw))
        mb = 1024.0 * 1024.0
        return StepTelemetry(
            step_ms=raw.last_step_ms,
            io_ms=raw.last_io_ms,
            compute_ms=raw.last_compute_ms,
            pause_ms=raw.last_pause_ms,
            bytes_read=raw.last_bytes_read,
            down_bytes_actual=raw.last_down_bytes_actual,
            down_bytes_possible=raw.last_down_bytes_possible,
            tiles_used=raw.last_tiles_used,
            tiles_total=raw.last_tiles_total,
            down_pread_calls=raw.last_down_pread_calls,
            hot_ram_mb=raw.hot_ram_bytes / mb,
            kv_ram_mb=raw.kv_ram_bytes / mb,
            stream_buf_mb=raw.stream_buf_bytes / mb,
            rss_mb=raw.rss_bytes / mb,
        )

    def prefill(
        self,
        tokens: Sequence[int],
        slot_id: int = 0,
        chunk_size: int = 16,
    ) -> np.ndarray:
        """Chunked prefill: amortizes MLP SSD reads across `chunk_size` prompt tokens at once."""
        self.reset_kv(slot_id)
        n = len(tokens)
        assert n > 0
        logits = None
        for p0 in range(0, n, chunk_size):
            p1 = min(p0 + chunk_size, n)
            is_last = p1 == n
            logits = self.forward_batch(
                token_ids=tokens[p0:p1],
                positions=list(range(p0, p1)),
                slot_ids=[slot_id] * (p1 - p0),
                logits_mode=BS_LOGITS_LAST if is_last else BS_LOGITS_NONE,
            )
        assert logits is not None
        return logits

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        prefill_chunk: int = 16,
        stream_cb: Optional[Callable[[str, StepTelemetry], None]] = None,
    ) -> Tuple[str, List[int]]:
        prompt_ids = self.tokenizer.encode(prompt)
        logits = self.prefill(prompt_ids, slot_id=0, chunk_size=prefill_chunk)
        generated: List[int] = []
        all_ids = list(prompt_ids)
        pos = len(prompt_ids)
        prev_text = ""

        for _ in range(max_new_tokens):
            next_id = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seen_tokens=all_ids,
            )
            generated.append(next_id)
            all_ids.append(next_id)

            if stream_cb is not None:
                full_text = self.tokenizer.decode(generated)
                delta = full_text[len(prev_text):] if full_text.startswith(prev_text) else self.tokenizer.decode([next_id])
                if not delta.endswith("\ufffd"):
                    prev_text = full_text
                    if delta:
                        stream_cb(delta, self.telemetry())

            if self.tokenizer.eos_token_id is not None and next_id == self.tokenizer.eos_token_id:
                break

            logits = self.forward_batch(
                token_ids=[next_id],
                positions=[pos],
                slot_ids=[0],
                logits_mode=BS_LOGITS_LAST,
            )
            assert logits is not None
            pos += 1

        return self.tokenizer.decode(generated), generated

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        prefill_chunk: int = 16,
    ) -> List[str]:
        """Micro-batched concurrent decode: amortizes every MLP SSD pass across all active prompts!"""
        B = len(prompts)
        if B == 0:
            return []

        eos = self.tokenizer.eos_token_id
        generated: List[List[int]] = [[] for _ in range(B)]
        all_ids: List[List[int]] = []
        positions: List[int] = []
        next_tokens: List[int] = []
        active: List[bool] = [True] * B

        # 1. Chunked prefill for each slot
        for s, text in enumerate(prompts):
            ids = self.tokenizer.encode(text)
            all_ids.append(list(ids))
            logits = self.prefill(ids, slot_id=s, chunk_size=prefill_chunk)
            tok = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seen_tokens=ids,
            )
            generated[s].append(tok)
            all_ids[s].append(tok)
            positions.append(len(ids))
            next_tokens.append(tok)
            if eos is not None and tok == eos:
                active[s] = False

        # 2. Lockstep micro-batched decode (1 SSD read per layer serves ALL active slots!)
        for _ in range(1, max_new_tokens):
            active_slots = [s for s in range(B) if active[s]]
            if not active_slots:
                break

            batch_toks = [next_tokens[s] for s in active_slots]
            batch_pos = [positions[s] for s in active_slots]
            batch_logits = self.forward_batch(
                token_ids=batch_toks,
                positions=batch_pos,
                slot_ids=active_slots,
                logits_mode=BS_LOGITS_ALL,
            )
            assert batch_logits is not None

            for idx, s in enumerate(active_slots):
                tok = sample_next_token(
                    batch_logits[idx],
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    seen_tokens=all_ids[s],
                )
                generated[s].append(tok)
                all_ids[s].append(tok)
                positions[s] += 1
                next_tokens[s] = tok
                if eos is not None and tok == eos:
                    active[s] = False

        return [self.tokenizer.decode(g) for g in generated]

    def collect_neuron_stats(self, calibration_texts: Sequence[str], chunk_size: int = 32) -> np.ndarray:
        """Run a fast chunked-prefill calibration pass to measure per-layer SwiGLU |activation| energy.

        Returns float32 array of shape [num_layers, intermediate_size] used for Exact Permutation
        Hot-Neuron Packing during conversion.
        """
        n_layers = int(self.manifest["num_hidden_layers"])
        inter = int(self.manifest["intermediate_size"])
        stats = np.zeros((n_layers, inter), dtype=np.float32)
        prev_ratio = self.mlp_keep_ratio
        self.mlp_keep_ratio = 1.0
        self._lib.bs_engine_set_neuron_stats_buf(
            self._handle, stats.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        )
        try:
            for text in calibration_texts:
                ids = self.tokenizer.encode(text)
                if ids:
                    self.prefill(ids, slot_id=0, chunk_size=chunk_size)
        finally:
            self._lib.bs_engine_set_neuron_stats_buf(
                self._handle, ctypes.POINTER(ctypes.c_float)()
            )
            self.mlp_keep_ratio = prev_ratio
        return stats

    def close(self) -> None:
        if self._handle is not None:
            self._lib.bs_engine_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "BilgeShardEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
