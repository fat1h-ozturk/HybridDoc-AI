# Çevrimdışı Sayfa Getirme Değerlendirmesi (BM25 ve İsteğe Bağlı Yerel E5)

Bu doküman, HybridDoc AI platformunun tek bir geliştirme dokümanı üzerindeki 20 soruluk çevrimdışı sayfa getirme (retrieval) temel hattını (varsayılan BM25 ve isteğe bağlı yerel dense E5) ve değerlendirme metodolojisini belgeler. Uygulamada isteğe bağlı Groq/Gemini/Ollama cevap üretimi bulunmakla birlikte, bu değerlendirme aracı herhangi bir cevap üretimi gerçekleştirmez. Çalışma masası BM25 varsayılanına ek olarak önceden hazırlanmış yerel E5'i de seçtirebilir; [arayüz hazırlık adımları](../README.md#yerel-pdf-çalışma-masası--hemen-çalıştırın) aynı sabit modeli kullanır. Bu CLI Chroma veya hibrit sıralama çalıştırmaz; yeni PDF asistanı ayrıca BM25 + E5 RRF hibrit araması sunar. Aşağıdaki dondurulmuş CLI ölçümleri UI veya cevap kalitesi değerlendirmesi değildir.

## Çalıştırma Komutları

### 1. Varsayılan BM25 Çalıştırma
Değerlendirme aracı repo kök dizininden, [README'deki çalışma masası gereksinimlerinin](../README.md#yerel-pdf-çalışma-masası--hemen-çalıştırın) kurulu olduğu sanal ortam kullanılarak harici ağ/model bağımlılığı olmadan çalıştırılır:

```bash
# Standart çıktıya UTF-8 JSON raporu basar:
python -m src.evaluation.evaluate_retrieval

# Raporu dosyaya kaydeder:
python -m src.evaluation.evaluate_retrieval --dataset eval_data/retrieval_questions.json --output eval_data/retrieval_baseline_bm25.json
```

### 2. İsteğe Bağlı Yerel Dense E5 Çalıştırma
Anlamsal getirme isteğe bağlıdır. Mevcut ortama bağımlılıklar kurulur (sıfırdan CPU kurulumlarında önce `python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu` kurulabilir):
```bash
python -m pip install -r requirements-semantic.txt
```
Ardından sabit model dosyaları açıkça önceden indirilir (asla PDF veya soru indirmez/göndermez, yalnızca genel model ağırlıklarını alır):
```bash
python -m src.embeddings.local_e5 --download
```
Varsayılan dışı özel bir önbellek dizini kullanılacaksa `--cache-dir <DIZIN>` parametresi hem hazırlık (`--download`) hem de yoğun değerlendirme adımına birebir aynı şekilde verilmelidir.

Çalışma zamanında tamamen çevrimdışı ve CPU üzerinde koşturulur:
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m src.evaluation.evaluate_retrieval --retriever dense --output eval_data/retrieval_baseline_dense_e5.json
```

## Doğrulama ve Değerlendirme Metodolojisi

### 25 Ekim 2026 yerel yeniden doğrulama

Sabit E5 modeli temiz kurtarma ortamına indirilip gerçek ağırlıklarıyla yeniden
çalıştırıldı. CPU ortamı: Python 3.13.16, `sentence-transformers==6.1.0`,
`torch==2.14.1+cpu`, `numpy==2.5.4` ve `transformers==5.20.2`.
Yukarıdaki çevrimdışı komutla 20 sorunun tüm E5 sonuçları ve metrikleri
`eval_data/retrieval_baseline_dense_e5.json` ile; yeniden çalıştırılan BM25
sonuçları da `eval_data/retrieval_baseline_bm25.json` ile birebir eşleşti.
Eski dondurulmuş raporlar değiştirilmedi.

Ayrıca Streamlit AppTest üzerinde gerçek modelle İngilizce anlam benzerliği
sorusu demo sayfa 2'yi, Türkçe bulut gizliliği sorusu sayfa 1'i ilk sırada getirdi.
Bu kontrol sırasında Python soket bağlantıları engellendi; bağlantı girişimi
sayısı sıfırdı. Belge indeksinin tekrar kullanılması, kaynak hash/kesitleri,
`answer_eligible=false`, yöntem değişiminde sonuç ve aktarım onayının
temizlenmesi ve BM25'e dönüş denetlendi. Karşılaştırma hâlâ aynı 20
geliştirme sorusuyla sınırlıdır.

Yerel Streamlit servisi yeni modülleri yüklemesi için yeniden başlatıldı;
HF/Transformers çevrimdışı modu ve iki CPU iş parçacığıyla çalışıyor. Ardından
Chromium tabanlı gerçek tarayıcıda E5 seçimi ve Türkçe gizlilik sorusunun sayfa
1'i ilk sırada getirmesi doğrulandı; ilk arama yaklaşık 9 saniye sürdü. Bu süre
tek makinedeki demo kontrolüdür, performans garantisi değildir.
Bağımlılıklar kurulduktan sonraki tam test paketi: **812 geçti, 0 başarısız,
0 atlandı**. Gerçek Groq/Gemini API erişimi bu doğrulamanın kapsamı dışındadır.

### Değerlendirme kuralları

1. **Model ve Temsil Yapısı:** Sabit `intfloat/multilingual-e5-small` modeli (revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`), safetensors formatında, uzak kod çalıştırmadan (`trust_remote_code=False`), CPU üzerinde ve 512 token sınırıyla (`max_seq_length=512`) çalışır. E5 formatı gereği sorgular `query: `, pasajlar `passage: ` önekiyle kodlanır ve normalize kosinüs benzerliği kullanılır. BM25 ile birebir aynı yerel metin dilimleri (native-span chunks) değerlendirilir; farklı bir metin parçalama (chunking) stratejisi değerlendirilmemiştir.
   - [Hugging Face multilingual-e5-small Model Kartı](https://huggingface.co/intfloat/multilingual-e5-small)
   - [Sentence Transformers Model API Referansı](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
2. **SHA-256 ve Birebir Alıntı (Evidence Quote) Doğrulaması:** Herhangi bir puan hesaplanmadan ve model yüklenmeden önce dokümanın SHA-256 özeti (`15a3830f84e76fb06d021d68fa986d13e79c608c9f198b3f3d934d1de4f685d6`) doğrulanır. Her soru için belirtilen altın sayfaların her birinin yerel metinde (`native_pages[page - 1]["text"]`) karakteri karakterine tam eşleşen bir alıntı (`quote`) kanıtına sahip olduğu kontrol edilir. Altın veri seti puanlar hesaplanmadan ÖNCE kaynak incelemesinden geçirilmiş ve dondurulmuştur (frozen). Geçersiz girdi durumunda kısmi skor üretilmez.
3. **Sıralama ve Metrikler:** Sıralama döndürülen ilk 5 pasaj üzerinden (`top five passages`) yapılır. Sayfa tekilleştirmesi (deduplication) yoktur; aynı sayfadan gelen mükerrer pasajlar ayrı sıraları tüketir. Sabit metrikler: **Hit@1**, **Hit@3**, **Hit@5** ve **MRR@5**. İlk ilgili pasaj `1 / sıra` puanı alır; ilk 5 sırada hiçbir altın sayfa bulunamazsa sonuç kaçırma (miss) sayılır ve bu sorgu için `0.0` eklenerek TÜM sorular genelinde ortalama (mean reciprocal rank) hesaplanır. Tüm metrikler 6 basamak duyarlıkla (`round(..., 6)`) hesaplanır. Skorlar görüldükten sonra veri seti veya model üzerinde hiçbir ince ayar (tuning) yapılmamıştır.

## Karşılaştırmalı Sonuçlar (BM25 vs. Yerel Dense E5)

Kayıtlı raporlardan (`eval_data/retrieval_baseline_bm25.json` ve `eval_data/retrieval_baseline_dense_e5.json`) alınan kesin metrikler:

| Kategori | Model | Soru Sayısı | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **lexical** | BM25 | 12 | 0.833333 | 1.000000 | 1.000000 | 0.902778 |
| | Dense E5 | 12 | 0.750000 | 0.916667 | 0.916667 | 0.833333 |
| **paraphrase** | BM25 | 6 | 0.333333 | 0.666667 | 1.000000 | 0.566667 |
| | Dense E5 | 6 | 0.333333 | 1.000000 | 1.000000 | 0.638889 |
| **cross_language** | BM25 | 2 | 0.500000 | 0.500000 | 0.500000 | 0.500000 |
| | Dense E5 | 2 | 0.500000 | 1.000000 | 1.000000 | 0.666667 |
| **Genel (Overall)** | **BM25** | **20** | **0.650000** | **0.850000** | **0.950000** | **0.761667** |
| | **Dense E5** | **20** | **0.600000** | **0.950000** | **0.950000** | **0.758333** |

## Kapsam, Nüanslar ve Sınırlar

- **Geliştirme Kapsamı ve Genellenemezlik:** Bu değerlendirme TEK BİR GELİŞTİRME PDF'İ üzerindeki dondurulmuş 20 soruyla sınırlıdır; genel/held-out benchmark değildir.
- **Bu 20 Geliştirme Sorusundaki Karşılaştırma:** İncelenen bu 20 soru kapsamında iki yöntem birbirine genel bir üstünlük kuramamıştır. Dense genel Hit@3'ü artırsa da (.95 vs .85), Hit@1 (.60 vs .65) ve MRR@5 (.758333 vs .761667) değerlerinde BM25 daha yüksek skor üretmiştir. Dense E5, BM25'in kaçırdığı `q20` sorusunu yakalamış (reciprocal rank 0.0 -> 0.333333) ancak BM25'in ilk sırada bildiği `q08` sözcüksel sorusunu ilk 5 dışına düşürerek kaçırmıştır (1.0 -> 0.0). Karşılaştırma mevcut yerel metin dilimlerini (native-span fragments) kullanır; farklı bir metin parçalama stratejisi denenmemiştir.
- **En Yakın Komşu Doğası:** Vektör arama aranabilir pasajlar bulunduğu sürece her zaman en yakın komşuları döndürür; kosinüs skoru kalibre edilmiş bir olasılık, yokluk denetimi (absence check) veya cevabın yeterliliği kanıtı değildir.
- **Pasaj ve Kanıt Ayrımı:** Kaba sayfa eşleşmesi (`matching a gold page`), o pasajın sorunun asıl alıntı kanıtını veya cevabını içerdiğini doğrulamaz.
- **İddia Yoktur:** Cevap kalitesi, halüsinasyon/çekinme (abstention) denetimi, OCR veya tam anlamsal çeviri iddiası yoktur.


## 26 Ekim 2026 hibrit asistan kontrolü

Yeni `apps/assistant.py` ekranı BM25 ve E5'in en çok 20'şer adayını RRF
(`k=60`) ile birleştirip ilk beş parçayı getirir. Aynı dondurulmuş 20 geliştirme
sorusu, aynı kaynak hash ve altın alıntı kontrolleriyle yeniden çalıştırıldı:

| Yöntem | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
| --- | --- | --- | --- | --- |
| BM25 | 0.65 | 0.85 | 0.95 | 0.761667 |
| E5 | 0.60 | 0.95 | 0.95 | 0.758333 |
| Hibrit RRF | 0.70 | 0.95 | 1.00 | 0.820833 |

Bu sonuç yalnızca aynı geliştirme setini kapsar; yeni sorulara genellenmiş
kalite iddiası değildir. Parametreler sonuç görüldükten sonra değiştirilmedi.
Mevcut BM25 ve E5 dondurulmuş raporları korunur; hibrit sonucu ayrıca kaydedildi.
