# Proje Planı — Yinelemeli LLM Eğitiminde Model Çökmesinin Veri Madenciliği ile Hafifletilmesi

Kaynak fikir: [raporlar/Model Collapse.pdf](raporlar/Model%20Collapse.pdf)

## 0. Fikrin Özeti (benimsenen çekirdek)

Bir dil modeli kendi sentetik çıktılarıyla nesiller boyu eğitildiğinde dağılımın kuyrukları
kaybolur (erken çöküş) ve sonunda anlamsızlaşır (geç çöküş). Öneri, pahalı LLM hakemleri yerine
**çift eksenli, deterministik ve hafif bir filtre (Dual-Filter Framework)**:

1. **Geometrik yoğunluk madenciliği** — embedding uzayında aşırı yoğun "merkez" örnekleri seyrelt.
2. **Perplexity sınırı** — seyrek "kuyruk" örneklerinde gürültüyü (gibberish) bilgilendirici nadir
   veriden ayır.
3. **Dengelenmiş yeniden besleme** — seyreltilmiş merkez + filtrelenmiş kuyruk karışımıyla bir
   sonraki nesli eğit.

Deney: TinyStories/Cosmopedia tohum verisi, SmolLM-135M / Qwen2.5-0.5B, 5 nesil, kontrol ve deney
hatları.

---

## 1. Geliştirmeye Açık Noktalar

### 1.1 Literatür ve özgünlük konumlandırması
| # | Sorun | Öneri |
|---|-------|-------|
| L1 | **Özgünlük riski:** Embedding tabanlı seyreltme ve PPL filtresi literatürde ayrı ayrı mevcut: SemDeDup (Abbas vd., 2023), D4 (Tirumala vd., 2023), PPL tabanlı budama (Wenzek vd., 2020 – CCNet; Marion vd., 2023; Ankner vd., 2024). | Katkıyı "yeni filtre" değil, **bu iki eksenin yinelemeli (recursive) eğitimde kuyruk korunumu için birleştirilmesi ve nesiller boyu etkisinin ölçülmesi** olarak konumla. Bu çalışmalar ilgili çalışmalar bölümüne girmeli. |
| L2 | Model çökmesinin "kaçınılmaz" olmadığını gösteren kritik çalışma eksik: Gerstgrasser vd. (2024), *Is Model Collapse Inevitable?* — veri **biriktirilirse (accumulate)** çöküş büyük ölçüde engelleniyor; **yerine koyma (replace)** rejiminde oluyor. | Deney rejimi açıkça tanımlanmalı (bkz. M6). Biriktirme rejimi ayrı bir baseline olmalı. |
| L3 | Diğer temel kaynaklar eksik: Dohmatob vd. (2024) *A Tale of Tails* (kuyruk kaybı ↔ ölçekleme yasaları), Alemohammad vd. (2023) *Self-Consuming Generative Models Go MAD*, Bertrand vd. (2023) yinelemeli eğitimin kararlılığı, Feng vd. (2024) doğrulama ile çöküşün önlenmesi. | Literatür taramasına ekle, `literature/` klasörüne PDF'leri koy. |
| L4 | **Atıf hataları:** "Active Learning and Coreset Selection in Deep Learning" başlığı yanlış → doğrusu Sener & Savarese (ICLR 2018), *Active Learning for Convolutional Neural Networks: A Core-Set Approach*. "Textbooks Are All You Need" ilk yazarı Gunasekar vd. (2023, phi-1); Li vd. (2023) devam çalışması phi-1.5'tir. Shumailov vd.'nin Nature sürümünün başlığı farklıdır: *AI models collapse when trained on recursively generated data* (2024). | Atıfları düzelt. (Tüm künyeler son halde tek tek doğrulanmalı.) |
| L5 | Başlıktaki "Önlenmesi" iddiası güçlü. | "Hafifletilmesi / Geciktirilmesi" daha savunulabilir; sonuçlar güçlüyse "önleme" kullanılabilir. |

### 1.2 Yöntem
| # | Sorun | Öneri |
|---|-------|-------|
| M1 | **PPL paradoksu:** Nadir/bilgilendirici kuyruk verisi doğası gereği yüksek PPL'e sahiptir; tek bir üst eşik tam da korunmak istenen kuyruğu eleyebilir. | (a) PPL'i **gerçek (nesil-0) veriyle eğitilmiş/dondurulmuş referans modelle** hesapla, üreten modelle değil. (b) Global değil **küme-içi/yerel (göreli) eşik** kullan. (c) Gibberish için ucuz sinyallerle destekle: n-gram tekrar oranı, gzip sıkıştırma oranı, alfabe dışı karakter oranı, ortalama kelime uzunluğu. (d) Aşırı **düşük** PPL (döngüsel tekrar) için alt eşik de düşün. |
| M2 | Yüksek boyutlu (384–768-d) uzayda KDE güvenilmez ve pahalı; DBSCAN `eps`'e aşırı duyarlı. | Yoğunluğu **k-NN mesafesi** ile tahmin et (FAISS ile hızlı), ya da PCA/UMAP ile 10–50 boyuta indirip KDE uygula. Kümeleme gerekiyorsa **HDBSCAN** kullan. Bu seçenekler ablasyonla karşılaştırılmalı. |
| M3 | "Merkez" ve "kuyruk" tanımı ve seyreltme oranı belirsiz. | Yoğunluk yüzdelikleriyle tanımla (ör. üst %X = merkez). Sert kesme yerine **ters-yoğunluk ağırlıklı örnekleme** (p ∝ density^-α) alternatifi dene; α hiperparametre. |
| M4 | %70/%30 karışım oranı keyfi. | Hiperparametre yap; 90/10, 70/30, 50/50 ablasyonu. Oranın nesiller boyu sabit mi uyarlanabilir mi olacağını belirle. |
| M5 | Embedding modeli belirtilmemiş; anlamsal embedding sözcüksel/sözdizimsel çöküşü kaçırabilir. | `all-MiniLM-L6-v2` veya `bge-small-en-v1.5`. Yoğunluğu isteğe bağlı olarak TF-IDF/n-gram özellikleriyle de hesaplayıp karşılaştır. |
| M6 | **Veri rejimi tanımsız:** her nesil yalnızca bir önceki neslin verisiyle mi (replace), yoksa birikmiş veriyle mi (accumulate) eğitiliyor? Her nesil önceden eğitilmiş baz modelden mi başlıyor, önceki nesilden mi? | Ana deney: **replace** rejimi (çöküşün gözlendiği zor senaryo), her nesil **aynı baz ağırlıklardan** ince ayar (Shumailov vd. protokolü). Her nesilde veri boyutu sabit (N örnek). Filtre veri kaybettiriyorsa fazla üretip (oversampling) N'e tamamla. |
| M7 | Örnekleme ayarları belirtilmemiş; sıcaklık/top-p kesmesi çöküşü doğrudan hızlandırır. | Varsayılan: temperature=1.0, top-p=1.0 (saf örnekleme). Ek analiz: top-p=0.9 ile çöküşün hızlanması. Prompt'lar: gerçek verideki hikâye başlangıçları. |
| M8 | "Kuramsal köprü" iddiası deneysel olarak desteklenmiyor. | Ucuz bir **oyuncak deney** ekle: 1-B/2-B Gauss karışımında yinelemeli tahmin → varyans çöküşü, ardından aynı yoğunluk filtresinin etkisi. Hem sezgi hem şekil sağlar, GPU gerektirmez. |

### 1.3 Deney tasarımı ve değerlendirme
| # | Sorun | Öneri |
|---|-------|-------|
| E1 | **Değerlendirme metrikleri hiç tanımlanmamış.** | Bkz. Bölüm 3. |
| E2 | **Tek baseline (ham veri) yetersiz:** filtre veri miktarını da azalttığı için iyileşmenin "filtreden" mi yoksa "daha az/farklı veriden" mi geldiği ayrılamaz. | Bkz. Bölüm 2 deney hatları: **rastgele alt küme** (aynı boyut), yalnız-yoğunluk, yalnız-PPL, SemDeDup, insan verisi karıştırma (%30 gerçek veri), biriktirme rejimi. |
| E3 | İstatistiksel geçerlilik yok. | Her hat için ≥3 tohum (seed); ortalama ± standart sapma / %95 GA raporla. |
| E4 | TinyStories zaten GPT-3.5/4 üretimi (sentetik). | Bunu açıkça belirt: nesil-0 = "gerçek dağılım vekili". Birincil veri: TinyStories (küçük model ve bütçe için en uygun); Cosmopedia ikincil/opsiyonel genelleme deneyi. |
| E5 | Qwen2.5-0.5B devasa ön eğitimli; ince ayarda çöküş dinamiği farklı ve pahalı. | Birincil: **SmolLM-135M** ince ayarı. Qwen2.5-0.5B yalnızca ölçek kontrolü olarak (bütçe kalırsa, tek tohum). |
| E6 | 5 nesil kısa olabilir. | Küçük modelde 5'ten başla; bütçe yeterse 10 nesle uzat. Hangi nesilde metriklerin ayrıştığını raporla. |
| E7 | Hesaplama bütçesi tahmini yok. | Faz 1'de tek nesil süresini ölç, toplam bütçeyi (hat × tohum × nesil) buna göre küçült. |

---

## 2. Deney Hatları

| Hat | Açıklama | Amaç |
|-----|----------|------|
| `raw` | Ham sentetik veri (kontrol, çöken hat) | Çöküşü göstermek |
| `random` | Filtreyle aynı boyutta rastgele alt küme | Veri miktarı etkisini ayırmak (**zorunlu**) |
| `density_only` | Yalnız yoğunluk seyreltme | Ablasyon |
| `ppl_only` | Yalnız PPL/gürültü filtresi | Ablasyon |
| `semdedup` | SemDeDup tarzı anlamsal tekilleştirme | Literatür baseline'ı |
| `dual_filter` | **Önerilen yöntem** | Deney grubu |
| `human_mix` | %30 sabit gerçek veri + %70 sentetik | Endüstri yaklaşımı (üst referans) |
| `accumulate` | Tüm nesillerin verisi biriktirilir | Gerstgrasser vd. referansı (opsiyonel) |

Ek analiz: `dual_filter + human_mix` birleşimi (yöntem endüstri yaklaşımına ek fayda sağlıyor mu?).

## 3. Değerlendirme Metrikleri (her nesil için)

**Kalite / sadakat**
- Gerçek (nesil-0) held-out test kümesinde perplexity — çöküşün birincil göstergesi.
- MAUVE (üretilen vs gerçek metin dağılımı).

**Çeşitlilik / kuyruk korunumu**
- Distinct-n (n=1..4), Self-BLEU.
- Embedding uzayında: ortalama ikili mesafe, kovaryans izi, **Vendi Score**.
- Unigram/bigram dağılımının nesil-0'a KL/JS ıraksaması; kelime dağarcığı kapsamı.
- **Nadir token geri çağırma:** nesil-0'da frekansı alt %10'daki token'ların nesil-k çıktılarında görülme oranı (kuyruk kaybının doğrudan ölçüsü).
- Zipf eğimi değişimi.

**Gürültü / geç çöküş**
- Tekrar oranı (repeated n-gram), gzip sıkıştırma oranı, ortalama uzunluk.

**Maliyet**
- Filtre çalışma süresi ve bellek (yöntemin "hafiflik" iddiası için).

Opsiyonel: küçük bir örneklemde insan veya LLM-hakem değerlendirmesi (yalnızca doğrulama amaçlı; yöntemin parçası değil).

## 4. Hipotezler
- **H1:** `raw` hattında nesil arttıkça test PPL artar, çeşitlilik metrikleri ve nadir token geri çağırma düşer.
- **H2:** `dual_filter`, aynı veri boyutundaki `random` hattına göre çeşitlilik ve kuyruk metriklerinde anlamlı olarak daha iyidir.
- **H3:** İki eksenin birleşimi, tek eksenli ablasyonların her birinden daha iyidir.
- **H4:** `dual_filter`, LLM hakemine gerek olmadan `human_mix`'e yakın sonuç verir (veya ona ek fayda sağlar).

### Referans noktaları (alt ve üst sınır)

| Rol | Ayar | Neden |
|-----|------|-------|
| **Üst sınır (tavan)** | Nesil-0 modeli: yalnızca N gerçek dokümanla eğitim | *replace* rejiminde gerçek veriyle eğitilen her nesil bununla aynıdır; yalnızca sentetik veri seçen bir filtre bundan iyi olamaz (Shumailov vd. 2024'teki "orijinal veriyle eğitim" referansı). Tohum 0: test PPL 5.19, rare_recall 0.301. |
| Gerçek veriyle hafifletme | `accumulate` (Gerstgrasser vd. 2024), `human_mix` | Literatürde çöküşü önlediği gösterilen yöntemler. Gerçek veri kullandıkları için yöntemimizin hedefi, aşması gereken çıta değil. |
| **Alt sınır** | `raw` | Filtresiz sentetik veri; boyut eşlenmiş rastgele seçim. |

Raporlamada ham değerlerin yanında **kapatılan açık** verilir: her metrik için
`(raw − yöntem) / (raw − nesil-0)`. 0 = `raw` kadar, 1 = tavan kadar iyi (test PPL için; "yüksek iyi"
metriklerde işaret ters çevrilir). Tohum 0'da `human_mix` test PPL açığının %56'sını kapatıyor.

## 5. Fazlar ve Teslimatlar

| Faz | İçerik | Teslimat |
|-----|--------|----------|
| **F0 – Hazırlık** | Literatür PDF'leri, atıf düzeltmeleri, git, ortam (Python sanal ortamı, PyTorch, transformers, sentence-transformers, faiss, hdbscan) | `literature/`, `requirements.txt`, düzeltilmiş literatür özeti |
| **F1 – Oyuncak deney** | Gauss karışımında yinelemeli tahmin + yoğunluk filtresi | `notebooks/01_toy_gaussian.ipynb`, şekiller |
| **F2 – Altyapı** | Veri yükleme, nesil-0 ince ayarı, üretim, metrik modülü, config sistemi; tek nesil süre ölçümü | `src/` modülleri, nesil-0 modeli, bütçe tahmini |
| **F3 – Baseline çöküş** | `raw` ve `random` hatları, 5 nesil | Çöküşün yeniden üretildiğini gösteren eğriler (H1) |
| **F4 – Filtre geliştirme** | Yoğunluk (k-NN/KDE/HDBSCAN) ve PPL/gürültü bileşenleri; eşik ve oran ayarı **yalnız nesil-1 doğrulama verisinde** | `src/filters/`, filtre analiz notebook'u (elenen/korunan örnek incelemesi) |
| **F5 – Ana deneyler** | Tüm hatlar × ≥3 tohum × 5 nesil | `results/` altında metrik tabloları |
| **F6 – Ablasyon & analiz** | Oran, α, embedding modeli, örnekleme sıcaklığı ablasyonları; istatistiksel testler | Şekiller, tablolar |
| **F7 – Raporlama** | Makale/rapor yazımı, sonuçların tartışılması, sınırlılıklar | `raporlar/` altında final rapor |

## 6. Riskler

| Risk | Önlem |
|------|-------|
| Küçük modelde 5 nesilde belirgin çöküş görülmemesi | Saf örnekleme + replace rejimi; gerekirse veri boyutunu küçült veya nesil sayısını artır |
| Filtrenin yalnızca rastgele seyreltme kadar iyi olması | Bu da raporlanabilir bir sonuç; ablasyonlarla nedenini analiz et |
| GPU bütçesinin yetmemesi | Qwen deneylerini çıkar, tohum sayısını 3'te tut, test kümesini sabit ve küçük tut |
| PPL filtresinin kuyruğu da elemesi | Referans modeli nesil-0 verisinden kur, yerel eşik kullan, elenen örnekleri elle incele |

---

## 7. Uygulama Durumu ve Uygulamada Alınan Kararlar (2026-10-15)

**Tamamlanan:** F0 (ortam, git, bağımlılıklar), F1 (oyuncak deney), F2 altyapısı (veri, ince ayar,
üretim, filtreler, metrikler, raporlama, birim testleri). Komutlar için `CLAUDE.md`'ye bak.

**Plandan sapmalar / netleşen tasarım kararları**
- **`random` hattı kaldırıldı:** Her hat aynı boyutta havuzdan tam N örnek seçtiği için `raw`
  (havuzdan rastgele N) zaten boyut eşlenmiş rastgele baseline'dır (E2'nin amacı tasarımla karşılanır).
- **Gürültü sınırları gerçek veriye kalibre:** PPL ve sezgisel özellik eşikleri el ile seçilmez;
  gerçek doğrulama verisinin %1/%99 kuantilleridir (M1'in uygulanışı). Alt PPL sınırı döngüsel
  tekrarları, üst sınır anlamsız metni yakalar.
- **Dejenere kuantil toleransı (2026-10-25):** Smoke testte alfabe dışı karakter oranının %99
  kuantili 0 çıktı (1000 gerçek hikâyeden yalnızca 1'inde bu tür karakter var), bu yüzden tek bir
  "$" içeren metin eleniyor ve nesil-1 havuzunun %37'si bu sınıra takılıyordu.
  `filter.bounds.heuristic_tolerance.nonalpha_ratio: 0.005` eklendi: sınır bundan daha katı olamaz.
  Değer, gerçek veride görülen en yüksek değerin (0.0022) yaklaşık iki katı; smoke havuzlarındaki
  kod, markup ve Latin dışı alfabe içeren çıktılar bunun üstünde. Nesil-1 havuzunda sezgisel
  sınırların elediği metin sayısı 99'dan 45'e indi.
- **Yoğunluk sıraya dönüştürülür:** k-NN / KDE / HDBSCAN skorları karşılaştırılabilir olmadığından
  seçim, yoğunluk sırası (0, 1] üzerinden yapılır; merkez ağırlığı `rank^-alpha` (M2, M3).
- **`tail_quantile: auto`:** Oyuncak deneyde sabit 0.3 değeri kuyruğu merkezle aynı oranda seyreltti
  ve nadir mod raw'dan daha hızlı kayboldu. `auto = (1-center_frac)·N/M` ile temiz kuyruğun tamamı
  tutulur, yalnızca merkez seyreltilir.
- **Koşulsuz üretim (`prompt_mode: bos`):** Gerçek veriden prompt almak her nesle gerçek bilgi
  sızdırıp çöküşü yapay olarak yavaşlatır; `real_prefix` yalnızca ablasyon.
- **Ek hat `dual_human`:** Dual filtre + %30 gerçek veri (H4'ün ikinci yarısı).
- **Disk:** Ara nesil ağırlıkları saklanmaz; çalıştırma havuz dosyalarından kaldığı yerden devam eder.

**Oyuncak deney (F1) ilk bulguları** (N=200, 30 nesil, 5 tohum, 4 bileşenli 2-B GMM, son nesil):

| Hat | KL(gerçek‖model), %2 gürültü | KL, gürültüsüz | Nadir mod kütlesi (gerçek 0.04) |
|-----|------|------|------|
| raw | 2.39 ± 0.89 | 9.74 ± 5.56 | 0.010 / 0.029 |
| density_only | 6.15 ± 0.25 | 3.74 ± 0.39 | 0.001 / 0.012 |
| dual | 0.74 ± 0.61 | 0.70 ± 0.56 | 0.087 / 0.096 |
| human_mix | 0.71 ± 0.29 | 0.69 ± 0.26 | 0.010 / 0.030 |

- Dual filtre, gerçek veri kullanmadan human_mix düzeyinde KL'ye ulaşıyor.
- **Yalnız-yoğunluk tehlikeli:** Ters-yoğunluk ağırlıklandırma gürültüyü ve uç noktaları kayırıp
  varyansı patlatıyor; gürültü ekseni hem gürültüyü eliyor hem de bu pozitif geri beslemeyi frenliyor.
  Bu, iki eksenin birlikte gerekli olduğu iddiasını (H3) destekliyor.
- **Sınırlılık:** Dual filtre kuyruğu fazla temsil ediyor (nadir mod ≈0.09 > 0.04, varyans ≈14 > 9.7).
  `center_frac` / `center_alpha` ablasyonu (F6) bu dengeyi ölçmeli.

**Uçtan uca doğrulama:** 8 hattın tamamı küçük ölçekte (N=150, 2 nesil, 1 tohum) hatasız çalıştı ve
rapor modülü tablolarla grafikleri üretti. Bu ölçekteki sayılar bilimsel sonuç değildir.

**Mühendislik bulguları (RTX 4060 Laptop, 8 GB):**
- Windows/WDDM, VRAM dolunca hata vermeden paylaşımlı RAM'e taşıyor ve 10–30 kat yavaşlıyor.
  Mikro-batch 16 ile eğitim ~11 GB'a çıkıyordu → 8×2 biriktirme + gradient checkpointing (~3.6 GB).
- Perplexity hesabı tam logit tensörü yerine parçalı LM head ile yapılıyor (1.5 GB, ~15 kat hızlı).
- Üretimde KV önbelleği açıkça açılmalı (`use_cache=True`); kapalıyken 17 kat yavaş.

**Bütçe tahmini (N=10k, havuz 15k, ölçümlerden):** eğitim ~7 dk, üretim ~38 dk (6.5 doküman/sn),
özellikler + değerlendirme ~4 dk → **nesil başına ~50 dk**, hat×tohum başına (5 nesil) ~4 saat.
7 hat × 3 tohum ≈ 85 saat. Öneri: önce `raw`, `dual_filter`, `human_mix` × 3 tohum (~40 saat; H1, H2,
H4'ün ilk yarısı), sonra ablasyonlar. Bütçe yetmezse `data.n_train=5000` süreyi yarıya indirir.

**İlk gerçek çalıştırma (Colab T4, `raw`, tohum 0, N=10k, 2026-11-26):**

| Nesil | test PPL | rare_recall | distinct-2 | Vendi |
|------:|---------:|------------:|-----------:|------:|
| 0 | 5.19 | 0.301 | 0.332 | 27.0 |
| 1 | 5.50 | 0.278 | 0.332 | 27.0 |
| 2 | 5.66 | 0.258 | 0.340 | 28.0 |
| 3 | 5.76 | 0.247 | 0.336 | 28.3 |
| 4 | 5.85 | 0.230 | 0.340 | 28.6 |
| 5 | 5.93 | 0.201 | 0.341 | 29.3 |

- **H1'in çöküş kısmı tek tohumda gözleniyor:** gerçek test PPL'i 5 nesilde %14 arttı. Nadir kelime
  geri çağırma %33 düştü; dağılımın kuyruğu kayboluyor.
- **Çeşitlilik metrikleri ters yönde:** distinct-2 ve Vendi hafifçe arttı. T=1 saf örneklemede model
  hatalarını biriktirip gerçek dağılımdan uzaklaşan, daha "gürültülü" metin üretiyor (Shumailov vd.'nin
  dil modeli deneylerinde de görülen olasılıksız dizilerin artışı). Bu yüzden çeşitlilik tek başına
  "sağlıklı" yorumlanmamalı; `js_real_gen`, `frechet_real` ve `rare_recall` ile birlikte okunmalı.
  H1'in "çeşitlilik düşer" kısmı bu ayarda tutmayabilir; hipotez metni sonuçlar netleşince güncellenmeli.
- Eğitim kaybı nesil-0'da 1.63 iken sentetik veride ~2.0'a çıkıp sabit kalıyor: sentetik veri gerçek
  veriden daha yüksek entropili.
- **Süre:** nesil başına ~31 dk (üretim 24 dk, 10.5 doküman/sn, batch 128), hat×tohum ~2.7 saat.
  Yerel tahminin (~4 saat) altında. 8 hat × 3 tohum ≈ 55–60 saat (T4).

**İlk karşılaştırma (Colab T4, tohum 0, nesil 5; 2026-11-27):**

| Hat | test PPL | rare_recall | js_real_gen | frechet_real | Vendi |
|-----|---------:|------------:|------------:|-------------:|------:|
| nesil-0 (ortak) | 5.19 | 0.301 | 0.0228 | 0.0445 | 27.0 |
| `raw` | 5.93 | 0.201 | 0.0318 | 0.0648 | 29.3 |
| `dual_filter` | 5.92 | 0.206 | 0.0308 | 0.0581 | 29.5 |
| `human_mix` | **5.51** | **0.255** | **0.0259** | **0.0516** | 30.1 |

- **`dual_filter` ≈ `raw`:** test PPL, nadir kelime ve JS farkları tek tohum gürültüsünün altında.
  Yalnızca `frechet_real` nesil 3'ten itibaren açılan bir fark gösteriyor (0.058 vs 0.065, %10). H2 şu an
  **desteklenmiyor**; ≥3 tohum olmadan karar verilemez.
- **`human_mix` açıkça daha iyi:** PPL nesil 2'den sonra ~5.5'te düzleşiyor, nadir kelime kaybı yarı
  yarıya. %30 gerçek veri çapası beklenen etkiyi veriyor ve hedeflenen üst referans olarak çalışıyor.
- **Olası neden — çöküşün türü:** Bu ayarda çöküş çeşitlilik kaybı olarak değil, gerçek dağılımdan
  uzaklaşma (gürültü birikimi) olarak görünüyor: Vendi tüm hatlarda artıyor, JS/Fréchet artıyor.
  Yoğunluk ekseni çeşitlilik kaybına karşı tasarlandı; uzaklaşmaya karşı asıl araç gürültü ekseni.
  Ancak varsayılan ayarda perplexity sınırı yalnızca kuyruğa uygulanıyor (`ppl_scope: tail`) ve
  seçilen setin %70'ini oluşturan merkez PPL kontrolünden geçmiyor.
- **Süre:** `generate.batch_size=256` ile üretim 1426 → 1117 sn (%22 hızlı). Dual-Filter'ın özellik
  çıkarımı (embedding + referans PPL, 15k doküman) nesil başına ~2.5 dk ekliyor. Nesil başına ~29 dk.

**Seçim istatistikleri (`dual_filter`, tohum 0, havuz 15.000, kuyruk 3.000):**

| Nesil | Elenen (PPL) | Elenen (sezgisel) | Elenen kuyruk | Elenen merkez | Seçilen kuyruk | Seçilen merkez |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1196 | 425 | 1333 | 206 | 1667 | 8333 |
| 3 | 904 | 416 | 1020 | 250 | 1980 | 8020 |
| 5 | 763 | 433 | 885 | 256 | 2115 | 7885 |

- Kuyruğun %30–44'ü elenir, neredeyse tamamı PPL sınırıyla. Kuyruk gerçekten gürültü yoğun.
- Hedeflenen %30 kuyruk payına ulaşılmaz: temiz kuyruk 1.667–2.115 örnek, açık merkezden doldurulur.
  Gerçekleşen karışım ~%17–21 kuyruk / ~%79–83 merkez.
- Merkezde yalnızca sezgisel filtre çalışır (~%2 elenir). Seçilen setin ~%80'i PPL kontrolünden geçmez.
  Bu, `dual_filter ≈ raw` sonucunu ve `ppl_scope=all` deneyinin gerekliliğini destekler.
- Uzunluk kısalması çöküşün belirgin bir işareti: ortalama kelime sayısı 161 → `raw` 125,
  `dual_filter` 134, `human_mix` 142. Dual filtre kısalmayı yavaşlatıyor (n_words alt sınırı etkisi).

**`dual_ppl_all` (dual_filter + `ppl_scope=all`, tohum 0, L4, 2026-11-30):**

| Hat (nesil 5) | test PPL | rare_recall | JS | Fréchet | n_words |
|---|---:|---:|---:|---:|---:|
| raw | 5.929 | 0.201 | 0.0318 | 0.0648 | 125 |
| dual_filter | 5.923 | 0.206 | 0.0308 | 0.0581 | 134 |
| dual_ppl_all | 6.048 | 0.166 | 0.0312 | 0.0558 | 135 |
| human_mix | 5.513 | 0.255 | 0.0259 | 0.0516 | 142 |

- Hipotez desteklenmedi: PPL'i merkeze de uygulamak test PPL'ini ve nadir kelime geri çağırmayı
  **kötüleştirdi**; yalnızca Fréchet biraz iyileşti.
- PPL elemelerinin neredeyse tamamı üst sınırdan (nesil 1: 2676 üst, 24 alt). Havuzun nesil-0
  referansına göre medyan log-PPL'i nesiller boyunca düşüyor (1.956 → 1.869).
- Yorum: Üst PPL sınırı gürültüyle birlikte nadir kelime içeren gerçekçi metinleri de eliyor ve
  seçimi modun etrafına itiyor. Gürültü ile nadirlik bu sinyalde ayrışmıyor.
- Süre: L4'te nesil ~19.5 dk (T4'te ~29 dk).

**`ppl_only` (yalnız gürültü ekseni, havuzun tamamında, tohum 0, L4):** nesil 5'te test PPL 6.078,
rare_recall 0.142, Vendi 22.5, Fréchet 0.0596. Tüm hatların en kötüsü ve Vendi'nin düştüğü tek hat:
klasik varyans kaybı. Nesil başına 1.200–3.000 doküman elenir.

- `dual_ppl_all` ile karşılaştırma: aynı PPL elemesine yoğunluk ekseni eklenince Vendi 22.5 → 29.4.
  Yoğunluk ekseni çeşitliliği koruyor; PPL ekseni tek başına çöküşü hızlandırıyor.
- Üst sınırın üstündeki dokümanlar (nesil-1 havuzu, 2.676 doküman): akıcı ama anlamsal olarak tutarsız
  hikâyeler. Aynı zamanda iki kat nadir kelime (%3.3 / %1.7) ve üç kat sözlük dışı kelime (%2.1 / %0.8)
  içeriyorlar; rep3 daha düşük. Yani bu sinyalde "gürültü" ile "nadirlik" aynı dokümanlarda.
- Sonuç (tek tohum): Kuyruk korumayı hedefleyen bir yöntemde gerçek veriye kalibre edilmiş PPL üst
  sınırı ters etki yapıyor. Gürültü ekseninin yeniden tasarlanması gerekiyor.

**`density_only` (yalnız yoğunluk ekseni, tohum 0, L4):** 2×2 ablasyon tamamlandı.

| Nesil 5 | test PPL | rare_recall | Vendi | JS | Fréchet |
|---|---:|---:|---:|---:|---:|
| raw (filtre yok) | 5.929 | 0.201 | 29.3 | 0.0318 | 0.065 |
| density_only | 6.049 | 0.224 | 53.9 | 0.0448 | 0.133 |
| ppl_only | 6.078 | 0.142 | 22.5 | 0.0312 | 0.060 |
| dual_filter (ikisi) | 5.923 | 0.206 | 29.5 | 0.0308 | 0.058 |
| human_mix | 5.513 | 0.255 | 30.1 | 0.0259 | 0.052 |

- Oyuncak deneydeki örüntü LLM'de de tekrarlandı: yoğunluk ekseni tek başına seyrek (gürültülü) örnekleri
  kayırıyor; Vendi 29 → 54'e patlıyor, gerçeğe uzaklık (JS, Fréchet) iki katına çıkıyor. Nadir kelime
  geri çağırma ise `human_mix`'ten sonra en iyi.
- İki eksen birbirinin karşıtı gibi çalışıyor: yoğunluk kuyruğu korurken sürüklenmeyi artırıyor; PPL
  sürüklenmeyi frenlerken kuyruğu kesiyor. `dual_filter` ikisinin dengesi ve sonuçta `raw`'a eşit.
- Hiçbir seçim hattı test PPL'de `raw`'ı geçmiyor; yalnızca gerçek veri (`human_mix`) geçiyor.
**Gürültü sinyali taraması (`scripts/noise_signals.py`, Colab L4, 2026-11-30):** Nesil-1 ve `raw`
nesil-5 havuzları, gerçek doğrulama verisinin %99 kuantiline kalibre edilen beş alternatifle puanlandı
(seçilen set 10.000'e alt-örneklendi; test verisi kullanılmadı). Nesil-1 havuzu:

| Sinyal | Eleme | Ortalama PPL ile örtüşme | Elenenlerde nadir kelime | Kalan: rare_recall | Kalan: Fréchet(val) |
|---|---:|---:|---:|---:|---:|
| yok (rastgele) | – | – | (havuz %1.03) | 0.795 | 0.0354 |
| ortalama NLL (mevcut) | %17.7 | – | %1.73 | 0.752 | 0.0329 |
| medyan NLL | %11.8 | %92 | %1.81 | 0.776 | 0.0332 |
| kırpılmış %10 / %20 | %15.8 / %15.2 | %96 / %93 | %1.73 | 0.762 / 0.759 | 0.0331 / 0.0330 |
| yaygın token NLL | %17.1 | %91 | %1.64 | 0.762 | 0.0329 |
| cümle tutarlılığı | %2.7 | %58 | %1.81 | 0.800 | 0.0343 |

- PPL'in nasıl havuzlandığı fark etmiyor: tüm varyantlar aynı dokümanları eliyor; kuyruk kaybı eleme
  oranıyla orantılı. Sıçramaları kırpmak nadir kelimeyi kurtarmıyor, çünkü bu dokümanlarda NLL
  baştan sona yüksek.
- Cümle tutarlılığı (MiniLM kosinüsü) hem az eliyor hem de örneklerde yanlış şeyleri eliyor; anlamsal
  tutarsızlığın ölçüsü değil.
- `raw` nesil-5 havuzunda aynı tablo (ortalama NLL %21.4 eler, rare_recall 0.645 → 0.594).
- Temel bulgu: Bu havuzlarda nadir ve sözlük dışı kelimeler büyük ölçüde tutarsız dokümanlarda
  bulunuyor (elenenlerde nadir kelime oranı havuzun ~1.7 katı, tutarlılık sinyalinde bile). Doküman
  düzeyinde "gürültüyü at, nadirliği tut" ayrımı bu veride mümkün görünmüyor. `ppl_only`'nin test PPL'i
  de kötüleştirmesi, bu dokümanların gerçek metin olasılığı için net faydalı olduğunu gösteriyor.
- Oyuncak deneyde gürültü nadir moddan ayrı (uniform) üretilmişti; bu varsayım LLM havuzlarında
  geçerli değil.
- Yöntemsel eksik: metriklerde doğrulama PPL'i yok. Bundan sonraki varyant seçimleri test PPL'e bakılarak
  yapılmamalı; `val_ppl` eklenmeli.

**Karar (2026-11-30):**
- `metrics.json`'a `val_ppl` eklendi (gerçek doğrulama kümesi). Varyantlar arasındaki seçim yalnızca
  buna göre yapılır; `test_ppl` yalnızca raporlanır. Var olan nesil-0 metriklerine kayıtlı modelden
  bir kez eklenir. Önceki hatların nesil 1–5 modelleri kaydedilmediği için onlarda `val_ppl` yok.
- Gürültü ekseni ucuz sezgisel kontrollere indirildi; iki yeni hat (tohum 0):
  - `density_heur`: yoğunluk ekseni + sezgisel sınırlar, PPL sınırı yok.
  - `density_heur_a05`: aynısı, merkez ağırlığı `density_rank^-0.5` (daha yumuşak seyreltme).
- Karşılaştırma için `raw` tohum 0'ın `val_ppl` eğrisi de gerekiyor: `raw` ayrı bir hat adıyla
  (`raw_v`) L4'te yeniden çalıştırılır. Örnekleme GPU'ya ve batch boyutuna bağlı olduğu için eğitim
  verisi birebir aynı olmaz; bu aynı zamanda T4/L4 farkını ölçen bir tekrar olur (`raw` ile `raw_v`
  arasındaki fark, tek tohumdaki gürültü düzeyini gösterir).
- Bu varyantlar da `raw`'ı `val_ppl`'de geçemezse: tohum 1–2 ile mevcut hatlar sağlamlaştırılır ve
  olumsuz bulgu mekanizmasıyla raporlanır.

- Not: `raw`/`dual_filter`/`human_mix` T4 (fp16), diğerleri L4 (bf16) ile çalıştı. Nesil-0 ortak olduğu
  için etkisinin küçük olması beklenir, ama tohum 1–2 aynı kartta çalıştırılmalı.

**`density_heur`, `density_heur_a05`, `raw_v` (tohum 0, L4, 2026-12-01):**

| Nesil 5, yalnız L4 hatları | val PPL | test PPL | rare_recall | Vendi | JS | Fréchet |
|---|---:|---:|---:|---:|---:|---:|
| nesil-0 (tavan) | 5.251 | 5.192 | 0.301 | 27.0 | 0.0228 | 0.045 |
| `raw_v` (taban) | 6.106 | 6.035 | 0.191 | 29.3 | 0.0315 | 0.061 |
| `density_heur` | 6.104 | 6.033 | 0.218 | 42.6 | 0.0401 | 0.098 |
| `density_heur_a05` | **6.090** | 6.020 | **0.230** | 38.2 | 0.0371 | 0.078 |
| `density_only` | – | 6.049 | 0.224 | 53.9 | 0.0448 | 0.133 |
| `dual_ppl_all` | – | 6.048 | 0.166 | 29.4 | 0.0312 | 0.056 |
| `ppl_only` | – | 6.078 | 0.142 | 22.5 | 0.0312 | 0.060 |

- **Tek tohumdaki gürültü düzeyi büyük:** Aynı config'le `raw` (T4) 5.929, `raw_v` (L4) 6.035 test PPL.
  Nesil 1'de eğitim verisi birebir aynıyken fark 0.014; 5 nesilde 0.105'e büyüyor. Tüm L4 hatları
  6.02–6.08, T4 hatları 5.92–5.93: fark büyük olasılıkla sistematik (bf16/fp16) ama tek tekrarla
  rastgelelikten ayrılamaz. **Bu yüzden hatlar yalnızca aynı kartta karşılaştırılabilir.**
- **Düzeltme:** Önceki bölümlerde `dual_ppl_all` ve `density_only`'nin test PPL'i "kötüleştirdiği"
  sonucu T4 `raw` ile karşılaştırmaya dayanıyordu. L4 `raw_v` ile karşılaştırınca fark yok (±0.015);
  yalnızca `ppl_only` biraz kötü (+0.04). rare_recall ve Vendi'deki farklar ise tabandaki gürültüden büyük.
- **`val_ppl` kararı:** En iyi varyant `density_heur_a05`; `raw_v`'den her nesilde biraz düşük ama
  fark 0.015, yani PPL açığının %1.8'i. `density_heur` %0.2. Pratikte sıfır.
- **Kuyruk:** Yoğunluk ekseni nadir kelime açığının %25–35'ini kapatıyor (`human_mix` T4'te %54).
  Bedeli gerçek dağılımdan uzaklaşma: Fréchet +%28 (a05) / +%60, Vendi +%30–45. α=0.5 bu kaymanın
  yaklaşık yarısını geri alıp rare_recall'u korudu; yumuşak seyreltme daha iyi denge.
- Sezgisel filtre havuzun %4–4.5'ini eler (kuyruktan 260–305); kuyruk payı %27'ye çıkar (`dual_filter`'da %21).

**Tohum 0 sonucu (dürüst değerlendirme):**
- H1 (çöküş): destekleniyor. Test PPL 5 nesilde %14–16 artıyor, nadir kelime geri çağırma %33–37 düşüyor.
- H2 (dual filtre > rastgele): **desteklenmiyor** birincil metrikte (PPL). Yalnızca kuyruk metrikleri
  iyileşiyor ve bu iyileşme gerçeğe uzaklıkla birlikte geliyor.
- H3 (iki eksen > tek eksen): **desteklenmiyor.** Eksenler toplanmıyor, birbirini götürüyor.
- H4 (`human_mix`'e yakın): **desteklenmiyor.** `human_mix` PPL açığının %56'sını kapatıyor, en iyi
  filtre %2.
- Mekanizma: *replace* rejiminde filtre yalnızca modelin kendi örnekleri arasından seçer; kaybolan
  bilgiyi geri getiremez, yalnızca hangi hatanın tekrar edileceğini seçer. LLM havuzlarında nadir
  kelimeler tutarsız dokümanlarda yoğunlaşıyor, bu yüzden "kuyruğu koru" ile "gürültüyü at" doküman
  düzeyinde çelişiyor. Oyuncak deneydeki ayrılabilir gürültü varsayımı burada tutmuyor.

**Tohum 0–2, L4 (2026-12-02):** `raw_v`, `density_heur_a05` (3 tohum), `human_mix` (tohum 1–2).
Ayrıntı ve hoca için açıklamalı rapor: `raporlar/Ara_Rapor_2026-12-02.md`, veri `results/seeds_0_2/`.

| Nesil 5 | val PPL | rare_recall | Fréchet | Vendi |
|---|---:|---:|---:|---:|
| nesil-0 | 5.255 | 0.300 | 0.045 | 27.4 |
| `raw_v` | 6.124 ± 0.020 | 0.182 ± 0.008 | 0.063 | 28.5 |
| `density_heur_a05` | 6.109 ± 0.020 | 0.225 ± 0.004 | 0.091 | 41.2 |
| `human_mix` (t1–2) | 5.612 | 0.221 | 0.051 | 28.9 |

- `density_heur_a05` − `raw_v` (eşleştirilmiş): val PPL −0.016 (3/3 tohum, açığın %1.8'i);
  rare_recall +0.044 (açığın %37'si, `human_mix` %36); Fréchet +0.028.
- L4'te tohumlar arası val PPL sapması ~0.02. T4/L4 arasındaki 0.1 fark tek tohum gürültüsü değil,
  sistematik donanım etkisi (önceki "tek tohum gürültüsü ~0.1" yorumu düzeltildi).
- H2 ve H4 kısmen (yalnız kuyrukta), H3 desteklenmiyor. Karar hoca görüşmesinden sonra.

**Karar (hoca görüşmesi, 2026-12-08): gerçek veri bütçesi deneyi (rapor §9.B).**
Soru: Filtre gerçek veriye ek fayda sağlıyor mu, ya da aynı sonucu daha az gerçek veriyle mi veriyor
(%10 gerçek + filtre ≈ %30 gerçek)? Hedef: yöntemin "gerçek veri bütçesini azaltan seçim yöntemi"
olup olmadığını göstermek. Filtre `density_heur_a05` ayarında sabit. Deney düzeni değişmiyor
(replace, havuzdan tam N, aynı kontrol hatları). Tohum 0, L4:

| Hat | Sentetik seçim | Gerçek veri | Karşılaştırma |
|---|---|---:|---|
| `dual_human_a05` | filtre | %30 | `human_mix` ile → ek fayda var mı |
| `dual_human10_a05` | filtre | %10 | `human_mix` ile → bütçe azalıyor mu |
| `human_mix_v` | rastgele | %30 | `human_mix`'in L4 tekrarı; tohum 0'ınki T4'teydi |
| `human_mix10` | rastgele | %10 | `dual_human10_a05`'in kontrolü: kazanç filtreden mi, gerçek veriden mi |

- Ölçümler değişmiyor. `src.metrics.report` artık `gap_closed.csv` da yazıyor: taban `raw_v`, tavan
  nesil-0, yalnızca aynı GPU türündeki çalıştırmalar.
- Başarı ölçütü, önceden belirlenmiş haliyle:
  - **Bütçe iddiası:** `dual_human10_a05`'in val PPL'i `human_mix10`'dan belirgin biçimde iyi olmalı
    ve `human_mix`'e yaklaşmalı.
  - **Ek fayda iddiası:** `dual_human_a05`, `human_mix`'ten val PPL'de daha iyi olmalı ve Fréchet'i
    kötüleştirmemeli.
- Tohum 0 olumluysa kazanan hat ve kontrolü 5+ tohumla tekrarlanır.

**Sonuç (tohum 0, 2026-12-08):** Colab L4 vermedi; dört hattın hepsi **T4**'te çalıştı. Bu yüzden
karşılaştırma T4 referanslarıyla (`raw`, `human_mix`) yapıldı; aynı kart, aynı tohum.

| Nesil 5 (T4) | Gerçek | val PPL | test PPL | Nadir kelime | Fréchet | JS | Vendi |
|---|---:|---:|---:|---:|---:|---:|---:|
| nesil-0 (tavan) | %100 | 5.251 | 5.192 | 0.301 | 0.045 | 0.023 | 27.0 |
| `raw` (taban) | – | – | 5.929 | 0.201 | 0.065 | 0.032 | 29.3 |
| `human_mix10` | %10 | 5.796 | 5.735 | 0.217 | 0.056 | 0.030 | 30.2 |
| `dual_human10_a05` | %10 | 5.794 | 5.733 | 0.258 | 0.073 | 0.035 | 37.0 |
| `human_mix` / `human_mix_v` | %30 | – / 5.565 | 5.513 / 5.514 | 0.255 / 0.247 | 0.052 / 0.053 | 0.026 / 0.027 | 30.1 / 29.8 |
| `dual_human_a05` | %30 | 5.565 | 5.509 | **0.305** | 0.070 | 0.032 | 38.2 |

Kapatılan açık (test PPL; T4'te `raw`'ın val PPL'i yok), nadir kelime ve Fréchet:

| | test PPL | Nadir kelime | Fréchet |
|---|---:|---:|---:|
| `human_mix10` | %26 | %17 | %41 |
| `dual_human10_a05` | %27 | %57 | −%41 |
| `human_mix` (`_v`) | %56 (%56) | %54 (%46) | %65 (%60) |
| `dual_human_a05` | %57 | %103 | −%25 |

- **T4'te tekrar gürültüsü çok küçük:** `human_mix` ile `human_mix_v` test PPL'de 0.0006 farklı.
  Filtre hatlarının PPL farkları (val −0.001, test −0.002 / −0.004) bu düzeyde, yani sıfır.
- **Önceden belirlenen ölçütler karşılanmadı.**
  - Bütçe iddiası: %10 + filtre, %10 + rastgele ile PPL'de aynı ve %30'un çok gerisinde.
  - Ek fayda iddiası: %30 + filtre PPL'de `human_mix`'e eşit; Fréchet daha kötü.
  - Plana göre çok tohumlu tekrar yapılmaz.
- **Tutarlı ikincil bulgu: filtrenin nadir kelime etkisi gerçek veriden bağımsız ve toplanır.**
  Nadir kelime artışı her gerçek veri oranında aynı büyüklükte (+0.04–0.05): %0'da (L4, 3 tohum),
  %10'da ve %30'da. %10 + filtre nadir kelimede %30 gerçek veriye eşit. %30 + filtre nesil-0 düzeyine
  çıkıyor. Bedeli de her oranda aynı: Fréchet +0.015–0.02, Vendi +7–8.
- Yorum: Filtre modelin ürettiği metni gerçek dağılıma yaklaştırmıyor; daha geniş ve seyrek bir
  bölgeye yayıyor. Nadir kelime geri çağırma bunu ödüllendiriyor, PPL ve Fréchet ödüllendirmiyor.
  Nadir kelimelerin *doğru bağlamda* kullanılıp kullanılmadığı ölçülmedi (geri çağırma var,
  kesinlik yok).

**Sıradaki adım (2026-12-01):**
1. Tohum 0'da yeni filtre varyantı denenmez.
2. Tohum 1–2, **yalnızca L4**: `raw`, `density_heur_a05`, `human_mix` (tohum başına ~5 saat). Amaç:
   olumsuz bulguyu ve rare_recall / Fréchet ödünleşimini tohumlar arası sağlamlaştırmak.
3. İsteğe bağlı, tohum 0: `dual_human` (filtre + %30 gerçek veri). Filtrenin gerçek veriye *ek* bir
   faydası varsa (H4'ün ikinci yarısı), projenin olumlu katkısı bu olur.
4. Rapor: olumsuz sonuç + mekanizma (nadirlik/gürültü iç içeliği, yoğunluk kayması, tek tohum gürültüsü).

**Eski sıradaki adımlar:**
1. ~~Seçim istatistiklerine bak~~ (yukarıda).
2. Tohum 0 ile `ppl_only` (gürültü ekseni havuzun tamamında) ve `dual_filter` + `filter.dual.ppl_scope=all`
   varyantını (ayrı bir `experiment.line` adıyla) çalıştır. Hipotez: uzaklaşma rejiminde kazanç gürültü
   ekseninden gelir.
3. Ardından `raw`, `dual_filter`, `human_mix` için tohum 1 ve 2.
