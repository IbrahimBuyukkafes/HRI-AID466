# İçerik denetimi: anlatım varyantları ve quiz

`content/topics.json` (2 konu × 6 bölüm × 4 varyant) ile `experiment_materials/quizzes.json`
(konu başına 10 soru) karşılaştırıldı. Soru: **her quiz sorusunun cevabı, o bilginin geçtiği
bölümün dört varyantında da var mı?** Yoksa B koşulunda (uyarlama) quiz puanı, "ilgi"den değil
hangi varyantın çalındığından etkilenir ve öğrenme ölçümü karışır.

Yöntem: her sorunun doğru seçeneğindeki anahtar bilgi her varyant metninde elle arandı; süreler
`assets/audio/*.timing.json` `duration_ms` değerlerinden.

## Sonuç özeti

| Önem | Konu / bölüm / soru | Sorun |
|---|---|---|
| **Yüksek** | volcanoes, bölüm 5, soru 8 (Hawaii) | "Hawaii" yalnızca `surprising_fact` varyantında geçiyor. standard, short_summary ve question varyantlarında ada zinciri örneği yok. A koşulunda (hep standard) bu soru ancak ön bilgiyle cevaplanabilir; B'de bölüm 5 surprising_fact olarak çalarsa avantaj olur. |
| Orta | volcanoes, bölüm 4, soru 6 (%75, Pasifik Ateş Çemberi) | Doğru cevap (Pasifik Ateş Çemberi) dört varyantta da var, ama sorunun gövdesindeki "yüzde yetmiş beş" ipucu yalnızca `surprising_fact`'te geçiyor: o varyantı dinleyen soruyu metinle birebir eşleştirebiliyor. |
| Düşük | volcanoes, bölüm 6, soru 10 (tabakalı volkan — Fuji) | standard/short/question "tabakalı volkanlar" diyor, Fuji yok; surprising_fact "Fuji Dağı" diyor, "tabakalı" yok. Seçenekler çift (tür — örnek) olduğu için ikisinden de doğru şık bulunabiliyor; sorun yok ama iki farklı ipucu yolu var. |
| Düşük | volcanoes, bölüm 2, soru 3 (okyanus ortası sırtları) | surprising_fact "okyanus tabanında dev volkanik sırtlar" diyor, "okyanus ortası sırtları" adını vermiyor. "Basınç düşer" kısmı her varyantta var; doğru şık yine bulunabilir. |
| Düşük | bees, bölüm 5, soru 9 (kanat titreşimi, düşük frekans, anten) | short_summary'de "anten" ve "düşük frekans" yok, surprising_fact'te "düşük frekans" yok. "Kanat titreşimleri" her varyantta var ve diğer şıklar açıkça yanlış; etkisi küçük. |
| Bilgi | bees, bölüm 1, surprising_fact | Tek "?" içeren surprising_fact ("...biliyor muydunuz?"): curious ifadesi tetikleniyor; diğer 11 surprising_fact'te soru işareti yok. İfade sayısı farkı `check_session_log`'da zaten raporlanıyor. |
| Diğer 15 soru | — | Cevap dört varyantta da açıkça var. |

## Süre (maruz kalma) farkı

| Varyant | Arılar ort. sn | Volkanlar ort. sn | Kelime |
|---|---|---|---|
| standard | 26,6 | 26,1 | 45–57 |
| question | 18,7 | 18,9 | 25–36 |
| surprising_fact | 15,4 | 15,5 | 25–35 |
| short_summary | 9,3 | 10,0 | 15–22 |

Uyarlanan bölüm standard'ın %35–70'i kadar sürüyor. B koşulunda her uyarlama o bölümün
dinlenme süresini kısaltıyor; quiz farkı "ilgi arttı/azaldı"dan değil "daha az dinledi"den
gelebilir. Ayrıca B blokları A'dan kısa bitiyor (blok süresi koşula göre değişiyor).

## Öneriler

1. **Hawaii (yüksek):** ana deneyden önce düzeltin. İki seçenek:
   (a) volcanoes 5'in standard, short_summary ve question varyantlarına "örneğin Hawaii" ekleyin
   (ses dosyaları yeniden üretilir: `scripts/generate_audio.py`; süre ~1 sn artar), ya da
   (b) soru 8'i dört varyantta da geçen bir bilgiye çevirin (ör. "Sıcak nokta volkanlarında
   ada zincirinin oluşmasının nedeni nedir? — Sıcak nokta sabit kalırken levhanın hareket
   etmesi"). (b) ses değiştirmediği için daha az risklidir.
2. **%75 ipucu:** soru 6'nın gövdesinden "yüzde yetmiş beşini barındıran" kısmını çıkarın
   ("Dalma-batma zonlarının oluşturduğu volkanik yaylar hangi kuşak boyunca dizilir?").
3. **Analizde:** quiz'i bölüm bazında da puanlayın (her soru bir bölüme bağlı) ve B'de o bölümün
   çalınan varyantını kovaryat olarak ekleyin; blok süresini (veya dinlenen toplam saniyeyi)
   kovaryat olarak raporlayın. Bu tabloyu proposal'daki öğrenme analizinin yanına koyun.
4. Bulgular düzeltilene kadar `DEVIATIONS.md`'de "bilinen içerik sorunları" olarak anılmalı.

Bu dosyayı oluşturan kontrol elle yapıldı; içerik veya quiz değişirse tekrar edilmeli.
