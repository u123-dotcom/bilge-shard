"""BilgeShard Studio: Clean, light-mode local engineering workbench & micro-batch worker.

Runs a single ~1 GB RAM BilgeShardEngine in a background worker thread, grouping
submitted Turkish prompts into concurrent micro-batches while exposing live active
RAM, IO/CPU, and SwiGLU sparsity telemetry over an understated, offline-first UI.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

from .governor import CoolMode, ThermalGovernor
from .runtime import BilgeShardEngine


@dataclass
class JobRecord:
    id: str
    prompt: str
    max_tokens: int
    temperature: float
    repetition_penalty: float
    keep_ratio_used: float
    status: str  # queued | running | done | error
    output: str = ""
    error: str = ""
    created_at: float = 0.0
    finished_at: float = 0.0
    elapsed_s: float = 0.0
    batch_size_used: int = 1
    tok_per_s: float = 0.0


HTML_UI = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BilgeShard</title>
<style>
  :root {
    --bg: #f6f5f2;
    --surface: #ffffff;
    --surface-subtle: #faf9f7;
    --border: #e4e2dc;
    --border-strong: #cfccc4;
    --ink: #181816;
    --ink-2: #4f4e49;
    --muted: #7c7a72;
    --accent: #181816;
    --ok: #1f6f4a;
    --ok-bg: #ebf5ef;
    --run: #9a5b13;
    --run-bg: #fdf4e7;
    --err: #a32626;
    --err-bg: #fbeeee;
    --gen-bg: #f1f5f0;
    --gen-ink: #1b3a2b;
    --mono: "SF Mono", ui-monospace, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: var(--sans);
    background: var(--bg);
    color: var(--ink);
    font-size: 14px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }
  .page {
    max-width: 980px;
    margin: 0 auto;
    padding: 28px 24px 72px;
  }

  /* Header */
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 16px;
    flex-wrap: wrap;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 12px;
    flex-wrap: wrap;
  }
  .brand h1 {
    margin: 0;
    font-size: 19px;
    font-weight: 650;
    letter-spacing: -0.02em;
  }
  .brand .meta {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }
  .status-line {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-2);
  }
  .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ok);
  }
  .dot.busy { background: var(--run); }

  /* Instrument strip */
  .telemetry {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin: 18px 0 22px;
    overflow: hidden;
  }
  @media (max-width: 760px) {
    .telemetry { grid-template-columns: repeat(2, 1fr); }
  }
  .tel-cell {
    padding: 13px 16px;
    border-right: 1px solid var(--border);
  }
  .tel-cell:last-child { border-right: none; }
  .tel-label {
    font-size: 11px;
    font-weight: 500;
    color: var(--muted);
    letter-spacing: 0.02em;
  }
  .tel-val {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 17px;
    font-weight: 600;
    margin-top: 3px;
    color: var(--ink);
  }
  .tel-sub {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 3px;
  }

  /* Main composer card */
  .box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 22px;
  }
  .box-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 11px 16px;
    border-bottom: 1px solid var(--border);
    background: var(--surface-subtle);
    border-radius: 8px 8px 0 0;
  }
  .box-head span {
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-2);
  }
  .box-head .hint {
    font-weight: 400;
    color: var(--muted);
  }
  textarea {
    display: block;
    width: 100%;
    min-height: 112px;
    border: none;
    outline: none;
    resize: vertical;
    padding: 14px 16px;
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.6;
    color: var(--ink);
    background: transparent;
  }
  textarea::placeholder { color: #a3a098; }

  /* Inline parameter toolbar */
  .toolbar {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14px;
    flex-wrap: wrap;
    padding: 12px 16px;
    border-top: 1px solid var(--border);
    background: var(--surface-subtle);
    border-radius: 0 0 8px 8px;
  }
  .params {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    align-items: flex-end;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 11px;
    color: var(--muted);
  }
  .field select,
  .field input[type="number"] {
    height: 30px;
    background: var(--surface);
    color: var(--ink);
    border: 1px solid var(--border-strong);
    border-radius: 5px;
    padding: 0 8px;
    font-family: var(--mono);
    font-size: 12px;
  }
  .field input[type="range"] {
    width: 92px;
    height: 30px;
    accent-color: var(--ink);
    margin: 0;
  }
  .actions {
    display: flex;
    gap: 8px;
    align-items: center;
  }
  button {
    height: 32px;
    padding: 0 14px;
    border-radius: 6px;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 550;
    cursor: pointer;
    border: 1px solid transparent;
    transition: background 0.12s ease, border-color 0.12s ease;
  }
  button.primary {
    background: var(--accent);
    color: #ffffff;
  }
  button.primary:hover { background: #2e2e2a; }
  button.ghost {
    background: var(--surface);
    color: var(--ink-2);
    border-color: var(--border-strong);
  }
  button.ghost:hover { background: #efeee9; }

  /* Output feed */
  .feed-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 0 0 10px;
  }
  .feed-head h2 {
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-2);
  }
  .feed {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .entry {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 16px;
  }
  .entry-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
  }
  .tag {
    padding: 1px 7px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 500;
  }
  .tag.done { background: var(--ok-bg); color: var(--ok); }
  .tag.running { background: var(--run-bg); color: var(--run); }
  .tag.queued { background: #efeee9; color: var(--ink-2); }
  .tag.error { background: var(--err-bg); color: var(--err); }
  .entry-body {
    font-size: 14.5px;
    line-height: 1.65;
    color: var(--ink);
    white-space: pre-wrap;
  }
  .entry-prompt { font-weight: 600; }
  .entry-gen {
    background: var(--gen-bg);
    color: var(--gen-ink);
    padding: 1px 0;
    border-radius: 2px;
  }
  .empty {
    background: var(--surface);
    border: 1px dashed var(--border-strong);
    border-radius: 8px;
    padding: 26px 18px;
    text-align: center;
    color: var(--muted);
    font-size: 13px;
  }
</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div class="brand">
      <h1>BilgeShard</h1>
      <span class="meta" id="modelMeta">yükleniyor...</span>
    </div>
    <div class="status-line">
      <span class="dot" id="statusDot"></span>
      <span id="workerState">Hazır</span>
    </div>
  </header>

  <section class="telemetry" aria-label="Sistem telemetrisi">
    <div class="tel-cell">
      <div class="tel-label">Aktif Bellek (RSS)</div>
      <div class="tel-val" id="mRss">-</div>
      <div class="tel-sub" id="mRssSub">-</div>
    </div>
    <div class="tel-cell">
      <div class="tel-label">Adım Süresi (CPU / IO)</div>
      <div class="tel-val" id="mTime">-</div>
      <div class="tel-sub" id="mPause">-</div>
    </div>
    <div class="tel-cell">
      <div class="tel-label">SwiGLU Disk Tasarrufu</div>
      <div class="tel-val" id="mSaved">-</div>
      <div class="tel-sub" id="mPread">-</div>
    </div>
    <div class="tel-cell">
      <div class="tel-label">İş Kuyruğu</div>
      <div class="tel-val" id="mQueue">-</div>
      <div class="tel-sub" id="mDone">-</div>
    </div>
  </section>

  <section class="box">
    <div class="box-head">
      <span>Metin Tamamlama Kuyruğu</span>
      <span class="hint">Her satır ayrı bir görevdir · ⌘+Enter ile gönder</span>
    </div>
    <textarea id="promptBox" placeholder="Her satıra bir Türkçe metin başlangıcı yazın (birden fazla satır mikro-batch ile paralel işlenir):&#10;Türkiye Cumhuriyeti 29 Ekim 1923 tarihinde&#10;İstanbul Boğazı, tarih boyunca&#10;Modern tıpta genetik mühendisliği uygulamaları sayesinde&#10;Yenilenebilir enerji kaynakları arasında güneş enerjisi"></textarea>
    <div class="toolbar">
      <div class="params">
        <label class="field">Mod
          <select id="modeSel" onchange="saveSettings()">
            <option value="whisper">whisper</option>
            <option value="cool" selected>cool</option>
            <option value="balanced">balanced</option>
            <option value="perf">perf</option>
          </select>
        </label>
        <label class="field">Keep: <b id="krVal" style="color:var(--ink);font-family:var(--mono)">0.50</b>
          <input id="krRange" type="range" min="0.35" max="1.00" step="0.05" value="0.50" onchange="saveSettings()" />
        </label>
        <label class="field">Batch
          <input id="batchInp" type="number" min="1" max="8" value="4" style="width:54px" onchange="saveSettings()" />
        </label>
        <label class="field">Token
          <input id="tokInp" type="number" min="8" max="256" value="32" style="width:62px" onchange="saveSettings()" />
        </label>
        <label class="field">Temp
          <input id="tempInp" type="number" min="0" max="1.5" step="0.1" value="0.6" style="width:58px" onchange="saveSettings()" />
        </label>
        <label class="field">Rep.Pen
          <input id="repInp" type="number" min="1.0" max="1.4" step="0.02" value="1.05" style="width:64px" onchange="saveSettings()" />
        </label>
      </div>
      <div class="actions">
        <button class="ghost" onclick="fillExample()">4 Örnek Doldur</button>
        <button class="primary" onclick="submitJobs()">Çalıştır</button>
      </div>
    </div>
  </section>

  <div class="feed-head">
    <h2>Çıktılar</h2>
    <button class="ghost" style="height:26px;font-size:12px;padding:0 10px" onclick="clearDone()">Tamamlananları Temizle</button>
  </div>
  <section class="feed" id="jobsList"></section>
</div>

<script>
const krRange = document.getElementById('krRange');
const krVal = document.getElementById('krVal');
krRange.addEventListener('input', () => { krVal.textContent = Number(krRange.value).toFixed(2); });

document.getElementById('promptBox').addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    submitJobs();
  }
});

function fillExample() {
  document.getElementById('promptBox').value = [
    'Türkiye Cumhuriyeti 29 Ekim 1923 tarihinde',
    'İstanbul Boğazı, tarih boyunca',
    'Modern tıpta genetik mühendisliği uygulamaları sayesinde',
    'Yenilenebilir enerji kaynakları arasında güneş enerjisi'
  ].join('\\n');
}

async function saveSettings() {
  await fetch('/api/settings', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      mode: document.getElementById('modeSel').value,
      keep_ratio: Number(krRange.value),
      batch_size: Number(document.getElementById('batchInp').value),
      max_tokens: Number(document.getElementById('tokInp').value),
      temperature: Number(document.getElementById('tempInp').value),
      repetition_penalty: Number(document.getElementById('repInp').value)
    })
  });
  refresh();
}

async function submitJobs() {
  const raw = document.getElementById('promptBox').value;
  const lines = raw.split('\\n').map(s => s.trim()).filter(Boolean);
  if (!lines.length) return;
  await fetch('/api/jobs', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      prompts: lines,
      max_tokens: Number(document.getElementById('tokInp').value),
      temperature: Number(document.getElementById('tempInp').value),
      repetition_penalty: Number(document.getElementById('repInp').value)
    })
  });
  document.getElementById('promptBox').value = '';
  refresh();
}

async function clearDone() {
  await fetch('/api/jobs', { method: 'DELETE' });
  refresh();
}

let initialized = false;
async function refresh() {
  try {
    const [st, jb] = await Promise.all([
      fetch('/api/status').then(r => r.json()),
      fetch('/api/jobs').then(r => r.json())
    ]);
    document.getElementById('modelMeta').textContent =
      `${st.model.dir} · ${st.model.profile} · tile=${st.model.tile_size}${st.model.hot_neuron_packed ? ' · packed' : ''}`;

    const dot = document.getElementById('statusDot');
    dot.className = st.worker_busy ? 'dot busy' : 'dot';
    document.getElementById('workerState').textContent = st.worker_busy ? 'İşleniyor' : 'Hazır';

    const t = st.telemetry;
    document.getElementById('mRss').textContent = `${t.active_rss_mb.toFixed(0)} MB`;
    document.getElementById('mRssSub').textContent =
      `Hot ${t.hot_ram_mb.toFixed(0)} · KV ${t.kv_ram_mb.toFixed(0)} · Buf ${t.stream_buf_mb.toFixed(0)} MB`;

    document.getElementById('mTime').textContent =
      t.compute_ms > 0 ? `${t.compute_ms.toFixed(0)} / ${t.io_ms.toFixed(0)} ms` : '—';
    document.getElementById('mPause').textContent =
      t.compute_ms > 0 ? `termal mola: ${t.pause_ms.toFixed(0)} ms` : 'henüz adım yok';

    document.getElementById('mSaved').textContent =
      t.down_pread_calls > 0 ? `%${t.down_saved_pct.toFixed(0)}` : '—';
    document.getElementById('mPread').textContent =
      t.down_pread_calls > 0 ? `${t.down_pread_calls} pread çağrısı` : `keep=${Number(st.settings.keep_ratio).toFixed(2)}`;

    document.getElementById('mQueue').textContent = `${st.counts.queued} sırada`;
    document.getElementById('mDone').textContent = `${st.counts.running} aktif · ${st.counts.done} tamamlandı`;

    if (!initialized) {
      document.getElementById('modeSel').value = st.settings.mode;
      krRange.value = st.settings.keep_ratio;
      krVal.textContent = Number(st.settings.keep_ratio).toFixed(2);
      document.getElementById('batchInp').value = st.settings.batch_size;
      document.getElementById('tokInp').value = st.settings.max_tokens;
      document.getElementById('tempInp').value = st.settings.temperature;
      document.getElementById('repInp').value = st.settings.repetition_penalty;
      initialized = true;
    }

    const list = document.getElementById('jobsList');
    if (!jb.jobs.length) {
      list.innerHTML = '<div class="empty">Henüz çıktı yok. Yukarıya bir veya birden fazla satır yazıp <b>Çalıştır</b> butonuna basın.</div>';
    } else {
      list.innerHTML = jb.jobs.map(j => {
        const stats = j.elapsed_s
          ? `batch=${j.batch_size_used} · keep=${Number(j.keep_ratio_used).toFixed(2)} · temp=${j.temperature} · ${j.elapsed_s.toFixed(1)}s (${j.tok_per_s.toFixed(2)} tok/s)`
          : `batch=${j.batch_size_used} · bekliyor`;
        return `
          <article class="entry">
            <div class="entry-meta">
              <span>#${j.id} · ${stats}</span>
              <span class="tag ${j.status}">${j.status}</span>
            </div>
            <div class="entry-body"><span class="entry-prompt">${escapeHtml(j.prompt)}</span><span class="entry-gen">${escapeHtml(j.output || (j.error ? ' [HATA: ' + j.error + ']' : ''))}</span></div>
          </article>
        `;
      }).join('');
    }
  } catch (e) {}
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


class StudioWorker:
    """Single-engine background micro-batch processor for BilgeShard Studio."""

    def __init__(
        self,
        bshard_dir: str | Path,
        mode: CoolMode = "cool",
        keep_ratio: float = 0.5,
        batch_size: int = 4,
        max_tokens: int = 32,
        temperature: float = 0.6,
        repetition_penalty: float = 1.05,
        max_seq_len: int = 512,
        max_slots: int = 4,
    ):
        self.bshard_dir = Path(bshard_dir)
        self.max_slots = max_slots
        self.engine = BilgeShardEngine(
            bshard_dir=self.bshard_dir,
            max_seq_len=max_seq_len,
            max_slots=max_slots,
            mode=mode,
            mlp_keep_ratio=keep_ratio,
        )
        init_tel = self.engine.telemetry()
        # Track active inference RSS (immune to macOS idle page compression dropping live RSS to ~11 MB)
        self.active_rss_mb: float = max(init_tel.rss_mb, init_tel.hot_ram_mb)

        self.settings: Dict = {
            "mode": mode,
            "keep_ratio": keep_ratio,
            "batch_size": min(batch_size, max_slots),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "repetition_penalty": repetition_penalty,
        }
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._jobs: List[JobRecord] = []
        self._stop = False
        self.worker_busy = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update_settings(self, data: Dict) -> None:
        with self._lock:
            if "mode" in data and data["mode"] in ("whisper", "cool", "balanced", "perf"):
                self.settings["mode"] = data["mode"]
                self.engine.governor = ThermalGovernor(mode=data["mode"])
            if "keep_ratio" in data:
                kr = max(0.2, min(1.0, float(data["keep_ratio"])))
                self.settings["keep_ratio"] = kr
                self.engine.mlp_keep_ratio = kr
            if "batch_size" in data:
                self.settings["batch_size"] = max(1, min(self.max_slots, int(data["batch_size"])))
            if "max_tokens" in data:
                self.settings["max_tokens"] = max(4, min(512, int(data["max_tokens"])))
            if "temperature" in data:
                self.settings["temperature"] = max(0.0, min(2.0, float(data["temperature"])))
            if "repetition_penalty" in data:
                self.settings["repetition_penalty"] = max(1.0, min(1.5, float(data["repetition_penalty"])))

    def enqueue(
        self,
        prompts: List[str],
        max_tokens: int,
        temperature: float = 0.6,
        repetition_penalty: float = 1.05,
    ) -> List[str]:
        ids: List[str] = []
        now = time.time()
        with self._cond:
            kr = float(self.settings["keep_ratio"])
            for p in prompts:
                jid = uuid.uuid4().hex[:8]
                self._jobs.insert(
                    0,
                    JobRecord(
                        id=jid,
                        prompt=p,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        repetition_penalty=repetition_penalty,
                        keep_ratio_used=kr,
                        status="queued",
                        created_at=now,
                    ),
                )
                ids.append(jid)
            self._cond.notify_all()
        return ids

    def clear_completed(self) -> int:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j.status in ("queued", "running")]
            return before - len(self._jobs)

    def get_jobs(self) -> List[Dict]:
        with self._lock:
            return [asdict(j) for j in self._jobs]

    def get_status(self) -> Dict:
        tel = self.engine.telemetry()
        m = self.engine.manifest
        with self._lock:
            if self.worker_busy and tel.rss_mb > 50.0:
                self.active_rss_mb = tel.rss_mb
            counts = {
                "queued": sum(1 for j in self._jobs if j.status == "queued"),
                "running": sum(1 for j in self._jobs if j.status == "running"),
                "done": sum(1 for j in self._jobs if j.status == "done"),
            }
            settings_copy = dict(self.settings)
            busy = self.worker_busy
            active_rss = self.active_rss_mb
        return {
            "worker_busy": busy,
            "settings": settings_copy,
            "counts": counts,
            "model": {
                "dir": self.bshard_dir.name,
                "profile": m.get("profile", "unknown"),
                "tile_size": m.get("tile_size", 64),
                "hot_neuron_packed": bool(m.get("hot_neuron_packed", False)),
            },
            "telemetry": {
                "active_rss_mb": active_rss,
                "live_rss_mb": tel.rss_mb,
                "hot_ram_mb": tel.hot_ram_mb,
                "kv_ram_mb": tel.kv_ram_mb,
                "stream_buf_mb": tel.stream_buf_mb,
                "io_ms": tel.io_ms,
                "compute_ms": tel.compute_ms,
                "pause_ms": tel.pause_ms,
                "down_saved_pct": tel.down_saved_pct,
                "down_pread_calls": tel.down_pread_calls,
            },
        }

    def _loop(self) -> None:
        while True:
            batch: List[JobRecord] = []
            with self._cond:
                while not self._stop:
                    queued = [j for j in reversed(self._jobs) if j.status == "queued"]
                    if queued:
                        bsz = int(self.settings["batch_size"])
                        batch = queued[:bsz]
                        kr_now = float(self.settings["keep_ratio"])
                        for j in batch:
                            j.status = "running"
                            j.batch_size_used = len(batch)
                            j.keep_ratio_used = kr_now
                        self.worker_busy = True
                        break
                    self._cond.wait(timeout=0.5)
                if self._stop:
                    return

            t0 = time.perf_counter()
            try:
                prompts = [j.prompt for j in batch]
                max_toks = max(j.max_tokens for j in batch)
                temp = batch[0].temperature
                rep_pen = batch[0].repetition_penalty
                outputs = self.engine.generate_batch(
                    prompts=prompts,
                    max_new_tokens=max_toks,
                    temperature=temp,
                    repetition_penalty=rep_pen,
                )
                dt = time.perf_counter() - t0
                tel = self.engine.telemetry()
                now = time.time()
                with self._lock:
                    if tel.rss_mb > 50.0:
                        self.active_rss_mb = tel.rss_mb
                    for j, out in zip(batch, outputs):
                        j.output = out
                        j.status = "done"
                        j.finished_at = now
                        j.elapsed_s = dt
                        j.tok_per_s = (max_toks * len(batch)) / max(dt, 1e-6)
                    self.worker_busy = False
            except Exception as e:
                with self._lock:
                    for j in batch:
                        j.status = "error"
                        j.error = str(e)
                    self.worker_busy = False

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self.engine.close()


def serve_studio(
    bshard_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    mode: CoolMode = "cool",
    keep_ratio: float = 0.5,
    batch_size: int = 4,
    max_seq_len: int = 512,
    max_slots: int = 4,
) -> None:
    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    worker_holder: Dict[str, Optional[StudioWorker]] = {"w": None}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, payload: Dict, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            worker = worker_holder["w"]
            assert worker is not None
            if self.path == "/" or self.path.startswith("/?"):
                raw = HTML_UI.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/status":
                self._send_json(worker.get_status())
            elif self.path == "/api/jobs":
                self._send_json({"jobs": worker.get_jobs()})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            worker = worker_holder["w"]
            assert worker is not None
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            if self.path == "/api/settings":
                worker.update_settings(body)
                self._send_json({"ok": True, "settings": worker.settings})
            elif self.path == "/api/jobs":
                prompts = [str(x).strip() for x in body.get("prompts", []) if str(x).strip()]
                max_tokens = int(body.get("max_tokens", worker.settings["max_tokens"]))
                temp = float(body.get("temperature", worker.settings["temperature"]))
                rep_pen = float(body.get("repetition_penalty", worker.settings["repetition_penalty"]))
                ids = worker.enqueue(
                    prompts,
                    max_tokens=max_tokens,
                    temperature=temp,
                    repetition_penalty=rep_pen,
                )
                self._send_json({"ok": True, "ids": ids})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_DELETE(self) -> None:
            worker = worker_holder["w"]
            assert worker is not None
            if self.path == "/api/jobs":
                removed = worker.clear_completed()
                self._send_json({"ok": True, "removed": removed})
            else:
                self._send_json({"error": "not found"}, 404)

    # Bind socket FIRST (auto-fallback to next free port if requested port is busy)
    httpd = None
    bound_port = port
    for candidate in range(port, port + 20):
        try:
            httpd = ReusableHTTPServer((host, candidate), Handler)
            bound_port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        raise RuntimeError(f"Could not bind any port in range {port}..{port + 19}")

    if bound_port != port:
        print(f"[BilgeShard] Port {port} kullanımda olduğu için otomatik olarak {bound_port} portuna geçildi.")

    effective_slots = max(max_slots, batch_size)
    worker = StudioWorker(
        bshard_dir=bshard_dir,
        mode=mode,
        keep_ratio=keep_ratio,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        max_slots=effective_slots,
    )
    worker_holder["w"] = worker
    print(
        f"[BilgeShard] Hazır -> http://{host}:{bound_port} | "
        f"model={bshard_dir} | mode={mode} | keep={keep_ratio} | batch={batch_size} | kv_ctx={max_seq_len}"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        worker.shutdown()
