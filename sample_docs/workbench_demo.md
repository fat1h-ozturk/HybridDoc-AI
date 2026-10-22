# Public local workbench demo

`workbench_demo.pdf` is original demonstration text dedicated to the public domain
under CC0-1.0. It contains two native-text pages and one deliberately unverified
formula (`x = y - 2`). No external document or private material is included.

Question/search: `source passages`

Expected first result: page 2, `Source passages are exact quotes from the document.`
The complete native page ends with `END OF DEMO PAGE TWO`. `quasar` yields no match.
The formula report shows a native crop, no OCR candidate and `answer_eligible: false`.
This predictable example tests lexical source retrieval, not reasoning or formula fidelity.

Oturum notu: Arama dizini ve açık alanlar oturumda ilk geçerli aramada hazırlanıp
yeniden kullanılır, belge/oturum değişiminde temizlenir (paylaşımlı önbellek yoktur).
Seçili `explicit_same_row` satırlarında yalnızca `Tarih`/`Date` etiketli ve takvim açısından
geçerli iki basamaklı gün/ay içeren `GG/AA/YYYY` değerleri ile `Telefon`/`Phone`/`Telephone`
etiketli ve belgelenen katı telefon formatındaki (ör. `+90 555 123 45 67`, 1–3 basamaklı ülke
kodu ve tek boşlukla ayrılan 3/3/2/2 basamaklı gruplar) satırlar matematik taramasından
muaftır; diğer etiketler, geçersiz takvim günleri veya farklı tarih ve telefon biçimleri
matematik engeline takılabilir. Formül metadata'sı içeren veya formül saptanan kaynaklar
ise her zaman engellenir (`answer_eligible: false`).
