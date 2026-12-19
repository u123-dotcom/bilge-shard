# BilgeShard — Proje Durumu ve Teknik Bellek (`PROJECT_STATE.md`)

> Bu dosya, projenin mimari hafızasını, tamamlanan işleri, alınan kritik mühendislik kararlarını ve sıradaki adımları kaydeder. Yeni bir oturumda çalışmaya başlarken ilk okunacak referans dokümandır.

**Son Güncelleme:** 19 Aralık 2026  
**Mevcut Sürüm:** `v0.3.1`  
**Hedef Donanım:** Apple M2 MacBook Air (8 GB Birleşik Bellek, 4P+4E CPU, fansız)  
**Hedef Model:** TÜBİTAK BİLGEM `BILGEM-AI/Bilge-9B-base` (`Qwen3ForCausalLM`, 36 katman, 144K Türkçe vocab)

---

## 1. Şu An Neredeyiz? (Mevcut Durum)

Proje **çalışan, doğrulanmış, benchmark'lanmış ve yerel web arayüzüne (Studio) sahip** eksiksiz bir `v0.3.0` durumundadır:

- [x] Sıfırdan C++17 ARM64 NEON (`vdotq_s32`) çıkarım çekirdeği (`libbilgeshard.dylib`)
- [x] PyTorch gerektirmeyen `F_NOCACHE` akışlı safetensors dönüştürücüsü (<500 MB RAM ile 17 GB dönüştürme)
- [x] Asimetrik bellek mimarisi: Hot-Attention (~811 MB RAM) + INT8 KV Cache (~148 MB) + Sıfır-RAM Embedding + Çift-tamponlu Cold MLP + Streamed LM Head
- [x] `Q4_0` (4.5 bpw) ve asimetrik `Q2_A` (3.0 bpw) blok kuantizasyon çekirdekleri (Python referansa karşı `cosine > 0.9993`)
- [x] Deneysel **SwiGLU Aktivasyon-Güdümlü Seyrek Tile Atlama** + **Türkçe Sıcak-Nöron Kümeleme (`Hot-Neuron Packing`)**
- [x] Paralel NVMe tile okuyucu + `pread` çağrı telemetrisi
- [x] macOS `QoS` (`BACKGROUND`/`UTILITY`) + `kern.memorystatus_vm_pressure_level` termal/bellek bekçisi
- [x] Chunked prefill + eşzamanlı mikro-batch (`batch=1..8`) + kesintiden devam eden JSONL kuyruk
- [x] **BilgeShard Studio** yerel web arayüzü (`python3 -m bilgeshard.cli serve`)
- [x] Gerçek `Bilge-9B-base` üzerinde kapsamlı bilimsel benchmark raporu (`REPORTS/BENCHMARK_REPORT.md` + `REPORTS/bench_results.json`)

---

## 2. Diskte Hazır Bulunan Yerel Varlıklar (`.gitignore` ile hariç tutulur)

| Yol | Boyut | Açıklama |
| :--- | :---: | :--- |
| `models/Bilge-9B-base/` | ~17 GB | Masaüstündeki `Bilge-9B-base.tar.gz` arşivinden çıkarılan ham BF16 model |
| `shards/tr_neuron_stats.npy` | ~2 MB | 6 Türkçe kalibrasyon metninden ölçülen `[36, 14336]` SwiGLU nöron enerji haritası |
| `shards/bilge9b_q4/` | 5.53 GB | Referans `q4_all`, `tile_size=64`, kümelemesiz |
| `shards/bilge9b_q4_t256_packed/` | 5.53 GB | **Önerilen yüksek kalite:** `q4_all`, `tile_size=256`, Türkçe Hot-Neuron Packed |
| `shards/bilge9b_mixed_t256_packed/` | 4.55 GB | **Önerilen en hızlı/en küçük:** `mixed_q4_q2`, `tile_size=256`, Türkçe Hot-Neuron Packed |

---

## 3. Dosya Haritası

- `Makefile` — `clang++ -O3 -std=c++17 -mcpu=apple-m2` ile `libbilgeshard.dylib` derler
- `csrc/bilgeshard.h` — Python `ctypes` için C ABI ve telemetri yapıları
- `csrc/quant.h` — `Q4_0`, `Q2_A`, on-the-fly `Q8` aktivasyon ve ARM64 NEON `vdotq_s32` dot çekirdekleri
- `csrc/qwen3_ops.h` — RMSNorm, Qwen3 QK-Norm, NeoX RoPE (`rope_theta=1e6`), SwiGLU, INT8 GQA KV Cache
- `csrc/streamer.h` — `F_NOCACHE` `pread_exact`, çift-tamponlu async prefetch thread'i, paralel coalesced tile okuyucu
- `csrc/engine.cpp` — `CoolThreadPool`, tam `Qwen3ForCausalLM` ileri geçiş, nöron profilleyici, `mach_task_basic_info` RSS telemetrisi
- `bilgeshard/safetensors_stream.py` — Zero-dependency BF16/F16/F32 akışlı safetensors okuyucu/yazıcı
- `bilgeshard/converter.py` — `.bshard` dönüştürücü (`q4_all`, `mixed_q4_q2`, `q2_mlp`, `--neuron-stats` permütasyon kümeleme)
- `bilgeshard/runtime.py` — `ctypes` köprüsü, `tokenizers 1.0` (`compile()`) UTF-8 güvenli Türkçe akış, `generate_batch`, `collect_neuron_stats`
- `bilgeshard/governor.py` — macOS bellek basıncı & CPU yüküne göre dinamik `layer_pause_ms` bekçisi
- `bilgeshard/queue_runner.py` — Kaldığı yerden devam edebilen JSONL mikro-batch arka plan işçisi
- `bilgeshard/web_app.py` — Sıfır bağımlılıklı **BilgeShard Studio** yerel HTTP sunucusu ve web arayüzü
- `bilgeshard/cli.py` — Birleşik CLI (`convert`, `calibrate`, `inspect`, `generate`, `batch`, `bench`, `serve`)
- `tests/make_mock_bilge.py` & `tests/test_end_to_end.py` — Tam doğrulama paketi
- `benchmarks/run_scientific_bench.py` — Tekrarlanabilir bilimsel kıyaslama paketi

---

## 4. Kritik Mimari Kararlar ve Öğrenilen İncelikler

1. **`Bilge-9B-base` `Qwen3ForCausalLM` mimarisidir** (Llama değil): per-head `q_norm` ve `k_norm` RoPE'tan önce uygulanır; `config.json` (Transformers 5.5.4) `rope_theta`'yı `rope_parameters.rope_theta` altında saklar.
2. **`tokenizers 1.0.0` uyumu:** `Tokenizer.from_file(...)` doğrudan `.encode()` vermez; `.compile()` çağrısı gerekir (`runtime.py` hem 0.x hem 1.0'ı otomatik destekler).
3. **`repetition_penalty = 1.0` varsayılanı:** `Bilge-9B-base` için `1.1` Türkçe akıcılığı bozabildiği için varsayılan `1.0` tutulmuştur.
4. **Logit DC Offset Tuzağı:** `Bilge-9B-base` ham logit ortalaması `+227` civarındadır; bu yüzden dağıtım kalitesi **merkezlenmemiş kosinüsle değil**, **merkezlenmiş Pearson `r`**, **KL-Divergence** ve **Top-5 örtüşmesi** ile ölçülmelidir.
5. **macOS `F_NOCACHE` + `tile_size=256` + Hot-Neuron Packing:** Küçük 64'lük sırasız tile'lar 2,000+ rastgele `pread` ile NVMe'yi yavaşlatıyordu; 256'lık kümeleme ile syscall sayısı ~9.3x azaldı ve `KL` 2.4x–6.15x iyileşti.

---

## 5. Gelecek Adımlar (İsteğe Bağlı Yol Haritası)

- [ ] **GitHub & LinkedIn Yayını:** Kodun temiz Git deposu olarak yayımlanması, Studio ekran görüntüsü / benchmark grafiklerinin eklenmesi.
- [ ] **Özel `Bilge-gemma3-27B-translate` Desteği:** Gemma 3 mimarisinin (`gelu_pytorch_tanh`, sliding window + global attention, 4 norm/layer) C++ motoruna eklenmesiyle 27B çeviri modelini de 8 GB M2'de ~2 GB RAM'le çalıştırmak.
- [ ] **Gelecek `Bilge-9B-it` / `Bilge-1B-base` Desteği:** TÜBİTAK yayımladığında doğrudan mevcut dönüştürücüyle tek komutla desteklemek.
- [ ] **Çift-Tamponlu `lm_head` & `Q2_A` Grup-64/128 Araştırması:** 330 MB `lm_head` okumasını son katman hesaplamasıyla örtüştürerek tek prompt'ta >1.1 tok/s hedeflemek.
- [ ] **Disk Temizliği (İstenirse):** Dönüştürme deneyleri bittiğinde 17 GB `models/Bilge-9B-base/` ve 13 GB masaüstü arşivi güvenle silinebilir.
