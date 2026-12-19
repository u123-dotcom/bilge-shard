# bilge-shard

TÜBİTAK BİLGEM'in `Bilge-9B-base` modelini 8 GB RAM'li fansız M2 MacBook Air üzerinde, GPU kullanmadan ve sistemi kasmadan (~1 GB RAM ile) çalıştırmak için sıfırdan yazılmış deneysel C++ (ARM64 NEON) + Python çıkarım motoru.

PyTorch, `llama.cpp` veya Ollama bağımlılığı yoktur. Model ağırlıkları bu repoda bulunmaz; kullanacak kişi modeli resmi kaynaktan kendisi indirip tek komutla `.bshard` formatına çevirir.

![BilgeShard arayüzü](docs/studio.jpg)

## Neden böyle bir mimari?

`Bilge-9B-base` (Qwen3 mimarisi, 36 katman, 144K sözlük, ham BF16 ~17 GB) normalde en az 24 GB VRAM istiyor. 8 GB RAM'li bir Mac'te 4-bit'e düşürülse bile (~5.5 GB) macOS'u swap'a düşürüp bilgisayarı kilitliyor.

Modelin iç dağılımına bakınca ağırlıkların **%70'inden fazlasının** sadece 36 katmandaki SwiGLU MLP matrislerinde (`gate_proj`, `up_proj`, `down_proj`) olduğu görülüyor. `bilge-shard` modeli tek parça RAM'e yüklemek yerine dörde ayırıyor:

```text
RAM (~1.0 GB sabit)
  ├── Hot-Attention (36 katman Q4_0 + QK-Norm/RMSNorm):   811 MB
  ├── INT8 GQA KV Cache (4 slot × 512 token):             149 MB
  └── Çift tamponlu akış + lm_head tamponu:               167 MB

SSD (F_NOCACHE + doğrudan pread, macOS önbelleğini şişirmez)
  ├── embed_f16.bin       -> RAM'e alınmaz, token başı 8 KB okunur
  ├── lm_head_q4.bin      -> 4096 satırlık bloklar halinde akar
  └── layers/mlp_00..35   -> gate+up çift tamponla önceden okunur;
                             down_proj 256 nöronluk bloklara bölünür,
                             zayıf bloklar diskten hiç okunmadan atlanır
```

Kısaca yaptığımız üç şey:
1. **Asimetrik bölme + ARM64 NEON (`vdotq_s32`):** Dikkat katmanları RAM'de kalıyor, MLP katmanları `Q4_0` (4.5 bpw) veya karma `Q2_A` (3.0 bpw) olarak SSD'den akıyor. Hesaplama Apple M2'nin SDOT komutlarıyla CPU'da yapılıyor (`~170–290 ms/token`), `QOS_CLASS_UTILITY`/`BACKGROUND` ile fansız kasa serin tutuluyor.
2. **Türkçe sıcak-nöron kümeleme (eğitimsiz):** SwiGLU'da `gate` satırları, `up` satırları ve `down` sütunları aynı permütasyonla yer değiştirdiğinde matematiksel sonuç değişmez. 6 Türkçe cümlelik kısa bir kalibrasyonla en aktif nöronların başa alınması (`tile=256`), `keep=0.50`'de rastgele `pread` sayısını **2032'den 218'e** indirdi ve kalite kaybını (`KL`) yarıdan fazla düşürdü.
3. **Mikro-batch:** Aynı katman SSD'den okunmuşken 4 veya 8 farklı metni aynı anda geçirerek disk okumasını bölüşüyoruz.

## Ölçümler (M2 MacBook Air 8 GB, CPU)

![BilgeShard benchmark ölçümleri](docs/benchmarks.png)

Kalibrasyonda yer almayan bir Türkçe test cümlesi üzerinde (`balanced` mod):

| Konfigürasyon | Disk | Aktif RAM | Okuma / Tok | `down` pread | IO / CPU | Hız | `Pearson r` | `KL` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q4_t64_unpacked` (`keep=1.00`) | 5.53 GB | 1,045 MB | 3,718 MB | 36 | 899 / 286 ms | 0.70 tok/s | 1.0000 | 0.0000 |
| `q4_t64_unpacked` (`keep=0.50`) | 5.53 GB | 982 MB | 3,151 MB | 2,032 | 965 / 224 ms | 0.67 tok/s | 0.9410 | 1.0271 |
| `q4_t256_packed` (`keep=0.70`) | 5.53 GB | 990 MB | 3,394 MB | 217 | 686 / 207 ms | 0.69 tok/s | 0.9932 | 0.1323 |
| `q4_t256_packed` (`keep=0.50`) | 5.53 GB | 983 MB | 3,151 MB | 218 | 547 / 174 ms | 0.73 tok/s | 0.9843 | 0.4262 |
| `mixed_t256_packed` (`keep=0.50`) | 4.55 GB | 983 MB | 2,311 MB | 217 | 486 / 172 ms | 0.98 tok/s | 0.9691 | 0.7556 |
| `mixed_t256_packed` (`batch=8, keep=0.70`) | 4.55 GB | ~1.0 GB | 2,482 MB / 8 | 223 | 600 / 965 ms | 3.70 tok/s | 0.9808 | 0.4044 |

Tüm deney detayları ve gerçek Türkçe çıktı örnekleri [REPORTS/BENCHMARK_REPORT.md](REPORTS/BENCHMARK_REPORT.md) dosyasında.

## Sınırlar (Dürüst Notlar)

- Bu bir sohbet hızlandırma aracı değil; 8 GB makinede arka planda/kuyrukla serin çalışan bir çıkarım motoru. Tek prompt hızı ~0.7–1.3 tok/s, 4–8'li batch ile ~2.2–3.7 tok/s civarında.
- `Bilge-9B-base` temel (completion) modeldir, sohbet (instruct) modeli değildir. Verilen metnin devamını getirir.
- `mixed_q4_q2` + düşük `keep` (`0.35–0.50`) birlikte açıldığında ezber bilgisi zayıflayabilir; en temiz Türkçe için `q4_t256_packed` + `keep=0.70` önerilir.

## Kurulum ve Kullanım

### 1. Derleme
Apple Silicon Mac'te `clang++` ve Python 3 yeterli:

```bash
make
pip3 install numpy tokenizers
```

### 2. Modeli İndirme (Kullanıcı Tarafından)
Model ağırlıkları repoda yoktur. `Bilge-9B-base` modelini resmi kaynaktan indirin:
- [bilge.gov.tr/acik-modellerimiz](https://www.bilge.gov.tr/acik-modellerimiz/) veya [huggingface.co/BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base)

İndirdiğiniz klasörde `config.json`, `model.safetensors` ve `tokenizer.json` dosyalarının bulunduğundan emin olun.

### 3. `.bshard` Formatına Dönüştürme (<500 MB RAM)
```bash
# İlk dönüşüm (~35 sn)
python3 -m bilgeshard.cli convert /yol/Bilge-9B-base ./shards/bilge9b_q4 --profile q4_all --tile-size 64

# Opsiyonel: Türkçe sıcak-nöron kalibrasyonu + tile=256 paketleme
python3 -m bilgeshard.cli calibrate ./shards/bilge9b_q4 --corpus cal_tr.txt --output ./shards/tr_stats.npy
python3 -m bilgeshard.cli convert /yol/Bilge-9B-base ./shards/bilge9b_q4_t256_packed \
  --profile q4_all --tile-size 256 --neuron-stats ./shards/tr_stats.npy
```

Karma 3-bit orta katmanlı daha küçük sürüm için `--profile mixed_q4_q2` verebilirsiniz.

### 4. Çalıştırma
```bash
# Web arayüzü (yerel, çevrimdışı)
python3 -m bilgeshard.cli serve ./shards/bilge9b_q4_t256_packed --mode cool --keep-ratio 0.7 --batch-size 4

# Terminalden tek metin tamamlama
python3 -m bilgeshard.cli generate ./shards/bilge9b_q4_t256_packed \
  --prompt "Türkiye Cumhuriyeti 29 Ekim 1923 tarihinde" \
  --max-tokens 48 --keep-ratio 0.7 --mode cool

# Kaldığı yerden devam eden JSONL toplu iş kuyruğu
python3 -m bilgeshard.cli batch ./shards/bilge9b_q4_t256_packed \
  --input jobs.jsonl --output results.jsonl --batch-size 4 --keep-ratio 0.7 --mode whisper
```

## Testler ve Benchmark

```bash
python3 tests/test_end_to_end.py
python3 benchmarks/run_scientific_bench.py
```

## Diğer Dosyalar

- [paper/BilgeShard_Technical_Report_TR.pdf](paper/BilgeShard_Technical_Report_TR.pdf) — 2 sayfalık akademik teknik rapor (LaTeX kaynağı: `paper/bilge_shard_tr.tex`)
- [REPORTS/BENCHMARK_REPORT.md](REPORTS/BENCHMARK_REPORT.md) — Ölçüm sonuçları ve gözlemler
- [CITATION.cff](CITATION.cff) — Akademik atıf / Zenodo DOI metaverisi
- [CHANGELOG.md](CHANGELOG.md) — Sürüm geçmişi
- [PROJECT_STATE.md](PROJECT_STATE.md) — Teknik notlar ve dosya yapısı

Model ağırlıkları TÜBİTAK BİLGEM'in kendi lisans koşullarına tabidir.
