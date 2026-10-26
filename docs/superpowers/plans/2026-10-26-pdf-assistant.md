# Yerel PDF asistanı

Goal: PDF yükle → soru sor → pasajları incele → kaynaklı Türkçe cevap al.
Architecture: Streamlit ana ekran; mevcut WorkbenchDocument, E5 ve cevap doğrulayıcısını yeniden kullan. Eski çalışma masası gelişmiş inceleme için korunur.
Constraints: Yerel varsayılan; API anahtarı gerekmez. Formül güven bayrakları değişmez. Metin/pasaj onayı açık eylemle alınır. Buluta otomatik geçiş olmaz. Kullanıcı uygulama kararlarını bize bıraktı ve yürütme istedi.

## 1. Arama
- [x] Gerçek BM25 ve sentetik encoder ile hibrit aramanın iki listeden de kaynakları koruduğunu, aynı parçayı tekilleştirdiğini, eşitlikleri deterministik çözdüğünü test et; eksik özellik nedeniyle kırmızı sonucu gör.
- [x] Reciprocal rank fusion (k=60) ekle; BM25/E5 puanlarını doğrudan toplama. En fazla 20'şer aday, 5 sonuç. Kaynak geometri ve uyarılarını mevcut yol zenginleştirsin.
- [x] Hedefli testleri çalıştır.

## 2. Kullanılabilir ana ekran ve yerel cevap
- [x] Yeni ana ekran için PDF/demo, soru, hibrit varsayılanı, kaynak seçimi, açık pasaj onayı, cevap ve belge/soru/yöntem/model değişiminde cevap sıfırlamayı test et; kırmızı sonucu gör.
- [x] apps/assistant.py ve src/assistant.py: sade ana ekran, kenar çubuğunda belge/model/arama ayarları; kaynak görüntüsü; aynı doğrulayıcıyla yerel Ollama cevapları; indirilebilir cevap ve alıntılar.
- [x] Yerel Qwen3 1.7B kur ve gerçek cevap/alıntı kontrolü yap. Model/servis eksikse uygulanabilir hata ve kurulum komutunu göster.
- [x] Hedefli testleri çalıştır; gerçek tarayıcıda PDF→soru→kaynaklar→cevap akışını doğrula.

## 3. Teslim
- [x] Tek komutla yerel servis/uygulama başlatma betiği ve README. Kurulum komutları ve dosya yolları açık olsun.
- [x] Tüm pytest; gerçek hibrit değerlendirmesi; yeni ana ekranı 8501 üzerinde başlat. Mevcut çalışma masasını 8502 üzerinde koru.
- [x] Değişikliği incelet, önemli sorunları gider, yerel commit ve devam kaydı oluştur.

## Doğrulama kaydı

- Hibrit testleri RED→GREEN; aynı 20 soruda Hit@1=.70, Hit@3=.95, Hit@5=1.00, MRR=.820833.
- Yeni ekran ve kaynak onayı testleri RED→GREEN; soru değişince cevap temizlenir, formül koruması sürer.
- Bağımsız kod incelemesi: envanter yenilenince seçilen modelin sessiz değişmesi eski cevabı bırakıyordu. İki regresyon RED→GREEN ile giderildi.
- Bağımsız kullanılabilirlik incelemesi: tarayıcıda yükleme, hibrit arama, kaynak kesiti ve hata mesajları doğrulandı. Kaynak görüntüsü yoksa nedenin gösterilmesi eklendi.
- Gerçek Qwen3: Türkçe olumlu cevap, tam kaynak alıntısı ve bilgi eksikliğinde çekimserlik geçti. Küçük Qwen2.5 dil hatası nedeniyle tercih edilmedi; kullanılmayan indirme silindi.
- Gerçek tarayıcı: hibrit varsayılanı, cevap üretimi, alıntılı indirme, yeni PDF yüklemesinde cevabın temizlenmesi ve yeni belge araması geçti.
- Eski tarayıcı testindeki React Aria menü yarışı ajan tarafından scroll olay sırasıyla yeniden üretildi. Kaydırma sonrası iki animation frame beklenerek giderildi; seçimde sunucu turu beklenir. Son tam paket: 822 geçti, 0 başarısız, 0 atlandı (58.80 saniye).
