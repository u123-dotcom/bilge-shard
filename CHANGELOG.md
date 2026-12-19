# Değişiklik Günlüğü

## 0.3.1 — 2026-12-19
- Web arayüzü (`bilgeshard/web_app.py`) açık temalı, sade bir çalışma alanına dönüştürüldü.
- `Temp` (0.6) ve `Rep.Pen` (1.05) ayarları, `4 Örnek Doldur` ve `⌘+Enter` kısayolu eklendi; port doluysa otomatik sonraki boş porta geçme eklendi.
- macOS'un boşta sayfa sıkıştırması yüzünden RSS'in `11 MB` görünmesi düzeltildi (son aktif adım RSS'i saklanıyor); varsayılan KV önbelleği `4×512` (~149 MB) yapıldı.

## 0.3.0 — 2026-12-19
- C++ motoruna nöron aktivasyon profilleyici (`bs_engine_set_neuron_stats_buf`) ve `pread` çağrı sayacı eklendi.
- `converter.py` içine `--neuron-stats` ile SwiGLU permütasyon tabanlı sıcak-nöron kümeleme ve `cli calibrate` komutu eklendi.
- `csrc/streamer.h` içinde parçalı `down_proj` okumaları 2 eşzamanlı okuyucuyla paralel hale getirildi.
- `bilgeshard/web_app.py` (yerel web arayüzü + arka plan mikro-batch işçisi) ve `benchmarks/run_scientific_bench.py` eklendi.
- Gerçek `Bilge-9B-base` üzerinde `q4_t64`, `q4_t256_packed` ve `mixed_t256_packed` karşılaştırması tamamlandı (`REPORTS/BENCHMARK_REPORT.md`).

## 0.2.0 — 2026-12-19
- Gerçek 17 GB `Bilge-9B-base` checkpoint'i `.bshard` formatına 35.8 saniyede (<500 MB RAM) dönüştürülüp ~1.0 GB RSS ile doğrulandı.
- `tokenizers 1.0` (`Tokenizer.compile()`) desteği, çok baytlı Türkçe karakterler için bölünmesiz akış ve `rope_parameters.rope_theta` uyumu eklendi.

## 0.1.0 — 2026-12-17
- İlk sürüm: akışlı safetensors okuyucu, `.bshard` dönüştürücü (`Q4_0`, `Q2_A`, tiled `down_proj`), C++ ARM64 NEON (`vdotq_s32`) motoru, `F_NOCACHE` çift tamponlu okuyucu, INT8 KV cache, macOS `QoS` + termal bekçi, JSONL kuyruk ve FP32/Q4/Q2 doğrulama testleri.
