# Benchmark Raporu

**Tarih:** 19 Aralık 2026  
**Donanım:** Apple M2 MacBook Air, 8 GB RAM, 4P + 4E CPU çekirdeği, fansız kasa, macOS (ARM64)  
**Model:** `BILGEM-AI/Bilge-9B-base` (`Qwen3ForCausalLM`, 36 katman, `hidden=4096`, `intermediate=14336`, 32Q/8KV GQA, 144K vocab, ham BF16: 17 GB)  
**Ham Ölçüm Verisi:** [bench_results.json](bench_results.json) · **Test Betiği:** [run_scientific_bench.py](../benchmarks/run_scientific_bench.py)

---

## 1. Kısa Özet

24 GB VRAM isteyen 9B parametreli `Bilge-9B-base` modelini 8 GB M2 MacBook Air'da GPU kullanmadan çalıştırıp üç fikri karşılaştırdık:
1. Katman bölme (Attention RAM'de sabit, MLP diskten `F_NOCACHE` ile akışlı)
2. SwiGLU `down_proj` seyrek blok atlama + eğitimsiz Türkçe sıcak-nöron kümeleme (`tile=256`)
3. Orta 32 katmanın MLP'sini asimetrik 3.0-bpw `Q2_A` ile sıkıştırma (`mixed_q4_q2`) + 4/8'li mikro-batch

Temel bulgular:
- Tüm testlerde aktif süreç belleği (RSS) **~980 – 1,045 MB** aralığında kaldı; sistem swap'a düşmedi.
- 6 Türkçe cümlelik kalibrasyonda (`24.6 sn`), en aktif %50 nöronun toplam SwiGLU enerjisinin **%68.8'ini**, en aktif %35 nöronun **%55.5'ini** taşıdığı görüldü.
- Kümelemesiz `tile=64` ile seyrek okuma yapıldığında küçük rastgele `pread` çağrıları (`2,032` çağrı/token) NVMe hızını düşürüyordu. `tile=256` + sıcak-nöron kümeleme bu sayıyı **218'e (9.3x)** düşürdü, IO süresini **965 ms → 547 ms** yaptı ve görülmemiş Türkçe cümlede `KL` hatasını `1.027 → 0.426` (2.4x) iyileştirdi.
- `mixed_t256_packed` toplam disk boyutunu **5.53 GB → 4.55 GB**'a düşürdü; 8'li mikro-batch'te (`keep=0.70`) **3.70 tok/s** hızına çıktı.

---

## 2. Bellek Dağılımı

| Bileşen | Konum | Format | Boyut (`q4_all` / `mixed`) |
| :--- | :--- | :--- | :---: |
| Attention (36 katman) + Normlar | RAM (sabit) | `Q4_0` + `FP32` | 811.2 MB |
| KV Cache | RAM (sabit) | `INT8` + `FP32 scale` | 148.5 MB (4×512 veya 1×2048) |
| Embedding (`144K × 4096`) | Disk (`pread`) | `FP16` | 1,125 MB (RAM: 0 MB) |
| MLP (36 katman, tiled `down_proj`) | Disk (`F_NOCACHE`) | `Q4_0` / `Q2_A` | 3,400 / 2,392 MB (tampon ~167 MB) |
| LM Head (`144K × 4096`) | Disk (`F_NOCACHE`) | `Q4_0` (4096 satır) | 330 MB (tampon ~9 MB) |

---

## 3. Mimari × Seyreklik Karşılaştırması

Kalibrasyon setinde yer almayan test cümlesi: **`"Modern tıpta genetik mühendisliği uygulamaları sayesinde"`** (`balanced` mod, greedy decode).

*Metrik notu:* `Bilge-9B-base` ham logit'lerinin ortalaması `+227` civarında sabit bir kaymaya (DC offset) sahip olduğu için merkezlenmemiş kosinüs benzerliği yanıltıcı şekilde `1.0000` çıkıyor. Bu yüzden kaliteyi **merkezlenmiş Pearson korelasyonu (`r`)**, **`KL(P_q4 || P_test)`** ve **Top-5 token örtüşmesi** ile ölçtük.

| Shard | `keep` | tok/s | IO (ms) | CPU (ms) | `down` pread | Okuma (MB) | `Pearson r` | `KL` ↓ | Top-5 | RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q4_t64_unpacked` (ref) | 1.00 | 0.70 | 899 | 286 | 36 | 3,718 | 1.0000 | 0.0000 | 5/5 | 1,045 |
| `q4_t64_unpacked` | 0.70 | 0.62 | 1,007 | 240 | 1,741 | 3,379 | 0.9877 | 0.4939 | 3/5 | 990 |
| `q4_t64_unpacked` | 0.50 | 0.67 | 965 | 224 | 2,032 | 3,151 | 0.9410 | 1.0271 | 3/5 | 982 |
| `q4_t64_unpacked` | 0.35 | 0.64 | 903 | 197 | 1,883 | 2,984 | 0.7672 | 6.6029 | 0/5 | 977 |
| `q4_t256_packed` | 1.00 | 0.66 | 844 | 373 | 36 | 3,718 | 0.9983 | 0.0228 | 4/5 | 903 |
| `q4_t256_packed` | 0.70 | 0.69 | 686 | 207 | 217 | 3,394 | 0.9932 | 0.1323 | 3/5 | 990 |
| `q4_t256_packed` | 0.50 | 0.73 | 547 | 174 | 218 | 3,151 | 0.9843 | 0.4262 | 3/5 | 983 |
| `q4_t256_packed` | 0.35 | 0.81 | 452 | 394 | 188 | 2,989 | 0.9659 | 1.0730 | 1/5 | 615 |
| `mixed_t256_packed` | 1.00 | 0.66 | 659 | 197 | 36 | 2,710 | 0.9857 | 0.2141 | 5/5 | 998 |
| `mixed_t256_packed` | 0.70 | 0.70 | 595 | 440 | 232 | 2,482 | 0.9808 | 0.4044 | 4/5 | 473* |
| `mixed_t256_packed` | 0.50 | 0.98 | 486 | 172 | 217 | 2,311 | 0.9691 | 0.7556 | 4/5 | 983 |
| `mixed_t256_packed` | 0.35 | 0.88 | 411 | 183 | 189 | 2,197 | 0.9549 | 1.2768 | 3/5 | 976 |

*\*macOS bellek sıkıştırıcısı nedeniyle bazı adımlarda anlık RSS daha düşük raporlanmıştır; aktif çalışma seti ~980–1,030 MB bandındadır.*

### Gerçek Türkçe Çıktı Farkları (Aynı Prompt)

- `q4_t64_unpacked` (`keep=1.00`): *"Modern tıpta genetik mühendisliği uygulamaları sayesinde genetik hastalıkların tedavisinde önemli ilerlemeler kaydedilmiştir. Bu ilerlemeler, genetik hastalıkların..."*
- `q4_t64_unpacked` (`keep=0.35`): *"Modern tıpta genetik mühendisliği uygulamaları sayesinde ortaya çıkmış olan genetik hastalıkların tedavisinde kullanılmaktadır. Bu hastalıkların oluşmasında rol..."* (anlam kayması)
- `q4_t256_packed` (`keep=0.50`): *"Modern tıpta genetik mühendisliği uygulamaları sayesinde hastalıkların tedavisinde önemli ilerlemeler kaydedilmiştir. Bu ilerlemeler arasında, özellikle genetik..."*
- `mixed_t256_packed` (`keep=0.50`): *"Modern tıpta genetik mühendisliği uygulamaları sayesinde, genetik hastalıkların tedavisinde yeni bir yaklaşım ortaya çıkmaktadır. Bu yaklaşım..."*

---

## 4. Mikro-Batch Ölçeklenmesi (`Batch = 1 → 4 → 8`)

| Shard | `keep` | Batch | Token / Süre | Hız | Hızlanma | IO (ms) | CPU (ms) | `pread` | RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `q4_t256_packed` | 0.50 | 1 | 12 / 14.4 s | 0.84 tok/s | 1.0x | 630 | 184 | 204 | 984 |
| `q4_t256_packed` | 0.50 | 4 | 48 / 19.6 s | 2.45 tok/s | 2.9x | 528 | 408 | 144 | 995 |
| `q4_t256_packed` | 0.50 | 8 | 96 / 32.9 s | 2.92 tok/s | 3.5x | 598 | 638 | 216 | 1,014 |
| `mixed_t256_packed` | 0.70 | 1 | 12 / 14.4 s | 0.84 tok/s | 1.0x | 584 | 173 | 223 | 992 |
| `mixed_t256_packed` | 0.70 | 4 | 48 / 17.9 s | 2.69 tok/s | 3.2x | 523 | 430 | 209 | 1,010 |
| `mixed_t256_packed` | 0.70 | 8 | 96 / 25.9 s | 3.70 tok/s | 4.4x | 600 | 965 | 223 | 620–1,010 |

---

## 5. Gözlemler

- **Kümeleme neden işe yaradı?** Rastgele dağılmış 64'lük bloklarda güçlü nöronlar zayıf nöronlarla aynı bloğa düştüğü için `keep=0.35`'te önemli sinyaller elendi (`KL = 6.60`, `Top-5: 0/5`). Güçlü nöronları baştaki 256'lık bloklarda toplamak hem kaliteyi korudu (`KL = 1.07`) hem de rastgele disk okumalarını 10 kat azalttı.
- **Pratik öneri:** Kalite öncelikliyse `q4_t256_packed` (`keep=0.70`, `temp=0.6`, `rep_pen=1.05`); toplu arka plan işlerinde hız ve daha az SSD okuması öncelikliyse `mixed_t256_packed` (`batch=4..8`, `keep=0.70`).
