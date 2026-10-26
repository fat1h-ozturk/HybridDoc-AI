# Kaynaklara dayalı cevap üretimi

## Ana PDF asistanı: yerel model, Gemini veya GPT

`apps/assistant.py` sol menüsündeki **Cevap sağlayıcısı** seçicisinde Ollama,
Gemini API ve OpenAI API bulunur. Varsayılan Ollama yereldir. Bulut sağlayıcısı
seçildiğinde API anahtarı maskeli oturum alanına girilir, model seçilir ve soru
aranır. Görünen tam pasajlar incelendikten sonra seçili sağlayıcı ve modele
soru/kaynak gönderim onayı gerekir. Yalnızca **Pasajları onayla ve cevapla**
düğmesi üretim isteği gönderir. Sağlayıcı/model/anahtar/soru/belge/kaynak değişimi
önceki cevabı ve gönderim onayını temizler; sağlayıcı değişimi anahtarı da siler.

Ana ekranda ortam anahtarı kullanımı varsayılan kapalıdır; `OPENAI_API_KEY` veya
`GEMINI_API_KEY` ancak ayrı onay kutusuyla etkinleştirilir. `.env` otomatik
okunmaz. **API anahtarını temizle**, ortam kullanımını da kapatır. Anahtarlar
kaynak önizlemesine veya indirilen cevaba eklenmez.

GPT, sabit `https://api.openai.com/v1/responses` endpoint'ine Bearer başlığıyla
bağlanır. İstek `store=false`, en çok 4096 çıktı tokenı ve strict JSON şeması
kullanır; GPT-5/6 modellerinde düşünme eforu `low` seçilir. Eksik/reddedilmiş
cevap, beklenmeyen araç çağrısı veya geçersiz alıntı gösterilmez. Gemini ve yerel
Ollama da tam kaynak alıntısını sınırlayan şemayı kullanır. Şema desteği iddianın
anlamsal doğruluğunu garanti etmez; alıntıyı inceleyin.

Yerleşik GPT kataloğu `gpt-6-luna`, `gpt-6.1-sol`, `gpt-6-astra`; Gemini
kataloğu `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon` içerir.
Model kimlikleri ve JSON çıktı biçimi
[OpenAI model kataloğu](https://developers.openai.com/api/docs/models),
[OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses),
[Gemini model kataloğu](https://ai.google.dev/gemini-api/docs/models) ve
[Gemini GenerationConfig](https://ai.google.dev/api/generate-content#v1beta.GenerationConfig)
ile kontrol edilmiştir. Hesap erişimi/kota ayrıca sağlayıcı tarafından belirlenir.
`HYBRIDDOC_OPENAI_MODELS` / `HYBRIDDOC_GEMINI_MODELS` en çok yirmi uygun model
kimliğini virgülle ayırarak özelleştirebilir; sessiz model/sağlayıcı geçişi yoktur.

## Gelişmiş çalışma masası

Arama ve kaynak inceleme varsayılan olarak model kullanmaz. Cevap üretimi
isteğe bağlıdır: **Kaynakları ara → Cevap üretimini etkinleştir → sağlayıcı ve
model seç → kaynakları seç, gerekirse kaynak onayı ver → önizlemeyi incele → Cevap üret**.
Arama yapıldığında cevap ve model denetimleri arama çubuğunun hemen altında görünür
ve Türkçe adım kontrol listesi (**belge → kaynaklar → sağlayıcı/model kurulumu → kaynak onayı (yalnızca belirsiz kaynak varsa) → bulut onayı (OpenAI/Groq/Gemini) → Cevap üret**) ile yönlendirilir.
Model kontrolleri uzun kaynak kartlarının arkasında kaybolmaz; istek JSON'u varsayılan olarak
daraltılmış açılır alanda tutulur. Düğme devre dışı olduğunda somut engel gerekçesi ve sonraki desteklenen adım düğme yanında bildirilir.
Etkinleştirme sırasında ilk sağlayıcı seçeneği **Groq API** olur. Sağlayıcı/model
seçimi, sayfa seçimi, normal yeniden çizim veya arama cevap isteği göndermez.
Buluta otomatik geçiş yoktur. Her yeni cevap için düğmeye tekrar basmak gerekir.

## Ortak kurulum

[README’deki yerel çalışma masası kurulumunu](../README.md#yerel-pdf-çalışma-masası--hemen-çalıştırın)
izleyin; arayüzü internete açmayın.
HTTPX doğrudan bağımlılıktır; ayrıca bir sağlayıcı SDK’sı gerekmez.
Mevcut kaynak kartları, görüntü kırpımları, sayfa/parça/formül incelemesi ve
kaynak indirmeleri aynı şekilde kullanılabilir. Model cevabı kaynak indirmesine
veya HTML raporuna eklenmez.

## OpenAI, Groq veya Gemini API — gelişmiş arayüzden kurulum

Yerel model indirme, Ollama veya terminalde anahtar/model tanımlama gerekmez.
Arama ve kaynak incelemesi anahtarsız kullanılabilir.

1. **Demo PDF** seçin veya kendi belgenizi yükleyip **Kaynakları ara** yapın;
   **Cevap üretimini etkinleştir** kutusunu işaretleyin.
2. **OpenAI API**, **Groq API** veya **Gemini API** seçin. Anahtarınızı yalnızca resmi
   [Groq anahtar sayfasından](https://console.groq.com/keys) veya
   [Google AI Studio’dan](https://aistudio.google.com/apikey) alın.
   **API anahtarı (yalnızca bu oturum)** adlı maskeli alana girin.
   Sohbete, Git’e veya komut satırı argümanına yapıştırmayın.
3. Modeli listeden seçin. Groq için `openai/gpt-oss-20b` ve
   `openai/gpt-oss-120b`, Gemini için `gemini-3.5-flash-lite` ve
   `gemini-3.8-flash` ve `gemini-4-argon` yerel önayarları sunulur. Listeyi göstermek veya
   anahtarı girmek ağ isteği yapmaz; model/anahtar erişimi sınanmış değildir.
   Hesabınızın model izni, ücreti ve kotası sağlayıcıya bağlıdır.
4. Gönderilecek kaynakları ve tam istek önizlemesini inceleyin. Belirsiz
   metinlerde görüntü kırpımı üzerinden tam pasaj veya etiket–değer onayı
   gerekir. Matematik engeli onayla kaldırılamaz.
5. Seçili sağlayıcının adını gösteren **bu belge için** bulut onayını verin;
   **Cevap üret** düğmesine basın. Yalnızca bu düğme soru ve seçili kanıtı
   gönderir. PDF dosyası, görseller ve diğer sayfalar yüklenmez. Sağlayıcının
   veri koşulları ve ücret/kotası geçerlidir.

Girilen anahtar yalnızca bu Streamlit oturumunun belleğinde tutulur;
`.env`, disk, önbellek, rapor veya indirmelere yazılmaz. Tarayıcıdan yerel
Streamlit sunucusuna geçer; arayüzü internete açmayın. Ortam anahtarı varsa
alan boşken ve **Alan boşsa seçili sağlayıcının ortam anahtarını kullan**
seçiliyken kullanılabilir. Değeri hiçbir zaman alana doldurulmaz/gösterilmez.
Girilen anahtar önceliklidir. **Anahtarı temizle** alanı boşaltır ve ortam
kullanımını kapatır; tekrar açmak açık bir tercihtir. Sağlayıcı değişimi alanı
siler; **Oturumu temizle** bütün oturum verisini siler. Başka oturuma veya
sağlayıcıya anahtar aktarılmaz.

Anahtar/sağlayıcı/model değişince eski cevap ve bulut onayı sıfırlanır.
Bulut onayı belge+sağlayıcı içindir; belge değişiminde yeniden gerekir.
Kaynak onayı ayrıca soru ve tam kanıta bağlıdır; kaynak/soru değişiminde
geçersizleşir. Arama, seçim, anahtar girişi, kaynak onayı ve normal yeniden
çizim cevap isteği göndermez. Başka sağlayıcıya/modele sessiz geçiş yoktur.

İleri kullanımda `OPENAI_API_KEY`, `GEMINI_API_KEY` veya `GROQ_API_KEY` ortam yedeği korunur.
`HYBRIDDOC_GEMINI_MODELS` yalnızca isteğe bağlı katalog geçersiz kılmadır;
temel kullanım için gerekmez. Boş/bozuk katalog engel gösterir; başka model
seçilmez. Kaldırıldığında yerleşik liste kullanılır. Model erişimi değişirse
[resmi Gemini kataloğunu](https://ai.google.dev/gemini-api/docs/models) kontrol edin.

Anahtar yalnızca sabit resmi endpoint’e auth başlığıyla eklenir:
Groq `https://api.groq.com/openai/v1/chat/completions` için `Authorization: Bearer`,
Gemini `https://generativelanguage.googleapis.com/v1beta/models/…:generateContent`
için `x-goog-api-key`. URL veya içerik önizlemesine eklenmez. Keyifî endpoint,
proxy ortamı, yönlendirme ve otomatik yeniden deneme kullanılmaz.
401/403 için anahtar ve proje/model iznini; 404 için model erişimini; 429 için
kota/hız sınırını kontrol edin. Zaman aşımında tekrar denemek için açıkça
düğmeye basın. Ham servis hata gövdeleri gösterilmez.
Bağlantı sınırı 2 saniye, üretim okuma sınırı 45 saniye; yanıt en çok 64 KiB,
yerel üretim okuma sınırı 180 saniyedir. Gemini/Groq/Ollama 1500, OpenAI 4096 çıktı tokenıyla sınırlanır.

Groq strict JSON şeması yalnızca belgelenmiş GPT‑OSS 20B/120B seçeneklerinde
kullanılır; diğer Groq modelleri kabul edilmez. Şema desteği kaynak doğruluğu
anlamına gelmez. Aynı deterministik kaynak kimliği, tam alıntı ve kullanıcı
onayı denetimleri tüm sağlayıcılar için de uygulanır. Yapılandırma, bağlantı/API
yetkisi veya gerçek cevap doğruluğu kanıtı değildir; **AGY aboneliği de API
kotası kanıtı değildir**.

## Yerel Ollama — isteğe bağlı

Ollama ayrıca kurulmuş, `127.0.0.1:11434` üzerinde çalışıyor ve bir **yerel**
model önceden indirilmiş olmalı. Kurulum/model indirme bu uygulamanın işi
değildir; resmi [Ollama belgelerini](https://docs.ollama.com/quickstart) izleyin.
Model seçimini kendi RAM/VRAM kapasitenize göre yapın; bu proje herhangi bir
modelin donanıma sığdığını veya iyi Türkçe cevap verdiğini ölçmüş değildir.

1. Belgeyi aradıktan sonra cevap üretimini etkinleştirin; **Ollama** seçin.
2. **Yerel model listesini oku / yenile** düğmesine basın. Bu yalnızca
   `GET /api/tags` envanteridir; soru, belge veya üretim isteği içermez.
3. Listelenen kurulu modellerden birini seçin. Liste boşsa uygun yerel model
   olmayabilir veya yalnızca uzak modeller bulunabilir. Bağlantı hatası ise
   model yokluğu kanıtı değildir; servis/adres durumunu yerelde kontrol edin.
4. Kaynak önizlemesini inceleyip **Cevap üret** düğmesine basın. Önce
   `POST /api/show` yalnızca model adıyla yerel metadata’yı denetler; sonra
   `POST /api/chat` önizlemedeki soru/kaynakları gönderir.

Adres sabittir; uzak endpoint veya proxy ortam değişkeni kabul edilmez.
Ollama’nın yerel API’si bulut modellerini de sunabildiğinden `remote_host`,
`remote_model` ve cloud etiketli modeller reddedilir; metadata yerel
model ağırlıklarını göstermiyorsa soru gönderilmez. Ek sunucu güvencesi için
Ollama’yı kendi yapılandırmanızda `OLLAMA_NO_CLOUD=1` ile yerel moda alın
([resmi açıklama](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)).
Yerel modelin metadata’sında bağlam kapasitesi yoksa üretim durur. Girdi için
UTF-8 bayt sayısıyla muhafazakâr bir token üst sınırı, 1500 çıktı tokenı ve
256 şablon tokenı payı kullanılır; istek en çok 8192 veya modelin bildirdiği
daha küçük bağlamla sınırlanır. Fazla büyükse tam kaynakları azaltın;
arka planda kesme yapılmaz. Bu kontrol donanıma sığma garantisi değildir.
Uygulama hiçbir servisi başlatmaz/durdurmaz ve model indirmez.

## Kanıt, alıntı ve sınırlar

- En çok beş kaynak seçilebilir. Varsa **tam** `source_context`, yoksa özgün
  `excerpt` kullanılır. Kaynak başına 4000, metadata dahil toplam 16000 karakter
  bütçesi uygulanır. Bütçeyi aşan kaynak **bütün olarak çıkarılır** ve sayı
  gösterilir; kesilerek alan ilişkisi değiştirilmez. Soru 1–2000 karakterdir.
- Önizlemedeki JSON tüm sağlayıcılara aynı kullanıcı içeriği olarak gider;
  sabit model talimatı ayrıca açılabilir. Her kaynağın belge özeti/parça/sayfadan
  türetilen sabit kimliği ve sayfası vardır. Dosya adı bulut içeriğine eklenmez.
- Model cevabı `answered` veya `abstained`, cevap metni ve kaynak kimliği +
  **birebir destekleyici alıntı** döndürmelidir. Bilinmeyen kaynak, metinde olmayan
  alıntı, boş cevap, alıntısız `answered` cevabı veya bozuk yapı reddedilir.
  `abstained` cevabında alıntı listesi boş olabilir. Alıntı denetimi,
  cevabın anlamsal doğruluğunu ya da alıntının iddiayı desteklediğini kanıtlamaz.
  Yanıt hiçbir zaman “doğrulanmış” olarak sunulmaz; kaynak incelemesi gerekir.
- Hiç kanıt yoksa çağrı yapılmaz. Eşleşen kaynakta sorulan bilgi yoksa modelden
  çekimser kalması istenir. Bu istem politikasıdır, model doğruluğu garantisi değildir.
- Native yatay metinde aynı taban çizgisinde, tek `:` ile ayrılan açık
  `Etiket: Değer` satırı varsa `association=explicit_same_row` kaydedilir.
  Etiket/değer ayrı span’lerde veya tek span’de olabilir; çizim sırası önemli
  değildir. `field_relation`, özgün span metinlerini/koordinatlarını, satır
  kutusunu ve kaynak kesitindeki birebir tam satır alıntısını taşır. Sayfa ve
  kaynak SHA korunur. Bu yalnızca çıkarım ilişkisidir; anlamsal doğruluk veya
  kişisel kimlik doğrulaması değildir, `answer_eligible=false` değişmez.
  Alan cevabının alıntısı hem etiketi hem değeri içeren tam satırı kapsamalıdır.
- Boş değer, yinelenen etiket (aynı değerle bile), yarışan sütunlar, sarılmış
  etiket, farklı satırdaki/yandaki metin veya dikey metin bu dar kuralla
  eşleştirilmez; `association=not_inferred` ve özgün kesit korunur. Sayfalar
  arasında eşleştirme yapılmaz. İki farklı alanın aynı değeri taşıması tek
  başına belirsizlik değildir. Algılanan hücre sınırını aşan eşleşmeler reddedilir;
  ayrı span’deki iki nokta ve reddedilen satırlardaki etiketler de yinelenmeye sayılır.
  Genel tablo/semantik form çözümleyici yoktur.
- Üretime uygun kaynaklar varsayılan seçilir. Her uygun olmayan BM25 eşleşmesi
  kimliği, sayfası ve engel gerekçesiyle görünür; kaynak kartı/kırpımı silinmez.
  `not_inferred` kaynak seçmek ayrıca kullanıcı onayı gerektirir;
  matematik kaynağını seçmek üretimi durdurur. Böylece ilgisiz belirsiz bir
  hit açık bir alanın kullanımını tek başına engellemez. Gönderilecek JSON
  yalnızca seçili tam kesitleri içerir; önizleme ve istek aynı kalır.
  Noktalama, sözcük sayısı, boşluk, girinti veya native blok üyeliği otomatik
  kabul sağlamaz. İki noktasız alt alta metinden alan ilişkisi çıkarılmaz.
- Sıradan metni kullanmak için **Gönderilecek kaynaklar** içinden ilgili
  kaynağı seçin. Panel tam metni ve özgün kırpımı tekrar gösterir.
  **Onay türü** iki ayrı seçenek sunar:
  - **Tam pasajı kaynak olarak kullan:** **Gösterilen tam pasajı kaynak olarak
    onaylıyorum** düğmesiyle bu soru için tam kesitin kaynak kullanımını
    onaylayın. Tek span, sarılmış paragraf ve karışık font metni için etiket
    veya değer seçimi gerekmez. `user_confirmation.kind=passage` alan ilişkisi
    onaylamaz; model belirsiz etiket–değer eşleştirmesi çıkaramaz.
  - **Etiket–değer ilişkisi:** Native parçalardan etiketi ve ona ait değeri
    ayrı seçip **Gösterilen etiket–değer ilişkisini onaylıyorum** düğmesine
    basın. Seçimler başlangıçta boştur; yeni metin yazılmaz, komşu değer
    otomatik atanmaz. `user_confirmation.kind=relation` ayrı ilişki beyanıdır.

  Kırpım gösterilemezse iki onay da kullanılamaz. Her onay yalnızca bu belge
  SHA’sı, soru ve seçili kaynakların tam içeriği/konumları için kullanıcı
  beyanıdır; uygulama doğrulaması değildir. `association=not_inferred`, özgün
  span/kutular ve `answer_eligible=false` korunur. İki onay türü de cevapta
  **tam kesit metni** alıntısı gerektirir; kısmi veya uydurma alıntı reddedilir.
  Kaynak/seçim/soru/belge veya onay türü değişirse onay ve eski cevap silinir.
  Etiket/değer seçimini değiştirmek yeniden ilişki onayı gerektirir.
  Onay veya yeniden çizim HTTP çağrısı yapmaz; ayrıca **Cevap üret** ve OpenAI/Groq/Gemini
  için belge gönderim onayı gerekir. Formül engeli iki onayla da aşılamaz.
- Formül adayları/grupları veya seçili kesitte matematik gösterimi varsa üretim
  yapılmaz. Metin eşleşmesi tam kaynak bandına genişletilirken bantla örtüşen
  mevcut formüller ve onları içeren gruplar güven bayraklarıyla birlikte korunur;
  açık alan ilişkisi bu engeli kaldırmaz. OCR/formül görüntüleri güvenilir zemin hâline gelmez. Sayfaya ait
  `math_status`, `detection_status`, `answer_eligible=false`, formül ve inceleme
  uyarıları korunur. Formülsüz bir metin pasajı aynı sayfadaki başka formül
  yüzünden matematik cevabı olarak sunulmaz; modelden formül çözmesi istenmez.
  Yalnızca seçili `explicit_same_row` ilişkisindeki dar formatlı satırlar (`Tarih`/`Date` için iki basamaklı gün ve ay ile geçerli `GG/AA/YYYY` takvim tarihi; `Telefon`/`Phone`/`Telephone` için 1–3 basamaklı ülke kodu ve tek boşlukla ayrılan 3/3/2/2 basamaklı gruplar, ör. `+90 555 123 45 67`) matematik taramasından muaf tutulur; diğer tarih/telefon biçimleri veya yalın değerler matematik engeline takılabilir. Formül engelleri ve `answer_eligible=false` durumu değişmez.
- Kaynak metin ve soru güvenilmeyen veri kabul edilir. İstem kaynak içindeki
  talimatların uygulanmasını yasaklar; hiçbir araç/çalıştırma yetkisi yoktur.
  Model cevabı ve alıntılar düz metin gösterilir.
- Belge değişince onay ve cevap silinir. Yeni arama, kaynak/model/sağlayıcı
  değişikliği eski cevabı kaldırır. Oturumu temizlemek tüm oturum verisini siler.
  Arama dizini (BM25) ve açık alanlar oturumda ilk geçerli aramada hazırlanarak
  yeniden kullanılır; belge veya oturum değişince temizlenir, paylaşılan önbellek veya durum yoktur.
- BM25 hâlâ sözcük aramasıdır; Türkçe iyelik ekleri ve genel etiket eşitlikleri
  düzeltilmiş değildir. LLM, getirilmeyen bir bilgiyi bulmuş sayılmaz. Güvenilir
  genel RAG, form ilişkileri ve formül doğruluğu bu kilometre taşının iddiası değildir.

## Çevrimdışı, açıkça simüle edilmiş gösterim ve testler

```bash
python -m pytest tests/test_answer_demo.py -q -s
python -m pytest tests/test_answers.py tests/test_cloud_setup.py tests/test_explicit_fields.py tests/test_source_confirmation.py tests/test_workbench_ui.py -q
python -m pytest -q
```

İlk komut **SİMÜLASYON** etiketli çıktı verir: Ankara/başkent düz metni, açık
`Father: Orhan Example` alanı, eksik nüfus bilgisi, iki sütunlu tamamen uydurma
form ve doğrulanmamış formül. PDF’ler testte üretilir. Cevap metinleri test
fikstürüdür; **gerçek çıkarım değildir**. HTTPX `MockTransport` kullanılır;
Ollama/OpenAI/Gemini/Groq’a bağlantı, API kotası, model indirme veya özel öğrenci belgesi yoktur.
Groq sınır testleri de sahte anahtarlarla HTTPX üzerinden yürütülür.
Streamlit AppTest; maskeli alan, oturum/sağlayıcı ayrımı, temizleme, seçim, tam gönderim içeriği, onay/reset, normal yeniden
çizimde çağrı olmaması, alıntılar, hata ve çekimserlik yollarını çalıştırır.
Ayrık native span + iki nokta alanları için Türkçe doğal soru, anne/baba/öğrenci
ayrımı, boş/yinelenen/çelişen alanlar, sütun/çizim sırası, sayfa rotasyonu,
sarılmış etiket, farklı satır ve formül korumaları sentetik PDF’lerle sınanır.
Donanım performansı ve gerçek model kalitesi bu testlerle ölçülmez.

Gerçek tarayıcı regresyonlarını çalıştırmak için:

```bash
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python -m pytest tests/test_workbench_browser.py -q
```

Bu testler demo PDF ile Groq ve Gemini için maskeli anahtar girişi, açık onaydan
önce istek gönderilmemesi, kaynaklı cevap gösterimi, anahtar değişiminde cevap/onay
sıfırlaması, güvenli 401 hatası ve sağlayıcı değişiminde anahtar temizliğini tarayıcıda
sınar. Sağlayıcı yanıtları yine HTTPX ile simüle edilir; gerçek anahtar veya API kotası
kullanılmaz. Test, Streamlit işleminin tamamlanmasını bekler; yalnızca bir kontrolün
ekranda görünmesi sonraki adım için yeterli sayılmaz. CI, tarayıcıyı ve sistem
bağımlılıklarını [Playwright kurulum adımıyla](https://playwright.dev/python/docs/browsers#install-system-dependencies)
hazırlar; temel yerel testlerde Playwright veya tarayıcı yoksa bu testler atlanır.

## Resmi kaynaklar (19 Ekim 2026’da kontrol edildi)

API şekilleri için [Groq API referansı](https://console.groq.com/docs/api-reference),
[Groq model bazında strict JSON desteği](https://console.groq.com/docs/structured-outputs),
[Ollama chat](https://docs.ollama.com/api/chat),
[model listesi](https://docs.ollama.com/api/tags),
[Ollama model metadata tipleri](https://github.com/ollama/ollama/blob/main/api/types.go),
[Gemini generateContent](https://ai.google.dev/api/generate-content),
[JSON yanıtları](https://ai.google.dev/gemini-api/docs/structured-output),
[model kataloğu](https://ai.google.dev/gemini-api/docs/models) ve
[anahtar yapılandırması](https://ai.google.dev/gemini-api/docs/api-key) kullanıldı.
Eski scout raporundaki model adları veya donanıma sığma tahminleri bu uygulamanın
dayanağı değildir. Bu geliştirmede canlı bulut isteği/hesap probu ve canlı yerel
çıkarım yapılmadı; tüm üretim yanıtları testlerde simüle edildi.
