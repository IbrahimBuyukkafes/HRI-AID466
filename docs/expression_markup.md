# Robot ifade işaretleri (content/topics.json)

Robotun yüz ifadeleri **metne** bağlıdır, stratejiye ya da koşula değil: aynı metin her
koşulda aynı ifadeleri üretir (`src/robot/markup.py`). Kontrol için: Şeref.

## Kurallar

| ifade | ne zaman | nasıl görünür |
|---|---|---|
| `neutral_speaking` | her bölümün başında (konuşmanın geri kalanı) | düz kaşlar, normal gözler, harfe göre ağız |
| `curious` | `?` ile biten bir cümle boyunca (ilk kelimesinden son kelimesine) | bir kaş yukarı, baş hafifçe yana eğik |
| `listening` | o soru cümlesinden sonraki sessizlik **en az 1,5 sn** sürerse | hafif baş sallama, hafif gülümseme, gözler katılımcıda |
| `surprised` | her `{surprise}` işaretinde, işaretli kelimeden itibaren 0,9 sn | kaşlar yukarı, gözler büyük, kısa bir "O" ağız (ilk 0,3 sn) |
| `pleased` | bölüm bitince (sonraki bölüme kadar) | gülümseme (eski robotun gülümsemesi), gülen gözler |

Geçişler 0,22 sn'lik yumuşak geçiştir (ease). Aynı anda birden fazla ifade geçerliyse
öncelik: surprised > listening > curious. `--static` modunda ve `robot.expressions: false`
iken hiçbir ifade gösterilmez ve loglanmaz.

1,5 sn eşiği: "question" varyantındaki bilinçli 3 sn'lik duraklama (TTS boşluklarıyla
ortalama 4,2 sn) dinleme sayılır; retorik bir sorudan sonraki doğal cümle arası (ölçülen
1,15 sn, arılar 1 surprising_fact) sayılmaz.

## İşaret biçimi

`{surprise}` işareti vurgulanacak kelimenin **hemen önüne**, boşluksuz yazılır:

    ... çiçek tarlasının {surprise}hem yönünü hem de uzaklığını ...

* İşaretler hiçbir zaman seslendirilmez: `scripts/generate_audio.py` ve
  `NarrationManager.get_text()` onları siler (`strip_marks`). İşareti eklemek/silmek
  sesi değiştirmez, ses dosyasının yeniden üretilmesi gerekmez.
* Kelime numarası, işaretler silindikten sonraki metinde boşlukla ayrılmış kelimelerin
  0'dan başlayan sırasıdır; `expression_start` olayındaki `word` alanı budur
  (`listening` ve `pleased` için -1).
* Bilinmeyen bir işaret (`{smile}` gibi) hata verir.
* Kural: her segmentin **her varyantında** (standard dahil) tam bir `{surprise}`, hep aynı
  çekirdek bilginin üzerinde. Böylece A koşulu (hep standard) ile B koşulu aynı sayıda
  "şaşırma" görür. Bu kural `tests/test_stage5_robot.py` ile denetlenir.

## Kelime zamanlaması

`<ses>.timing.json` (edge-tts WordBoundary) her kelimenin başlangıç ve süresini verir;
ifadeler ve harf-ağız eşlemesi bu zamanlara göre çalışır. Dosyalar şu komutla üretildi
(mp3'ler değişmedi; yeniden sentezlenen sesin süresi mevcut dosyayla 150 ms içinde
eşleşmeyen dosyaya zamanlama yazılmaz):

    python scripts/generate_audio.py --timing-only

48/48 dosya eşleşti; tüm metin kelimeleri zamanlamayla hizalandı. Zamanlama dosyası
yoksa kelime zamanları metin uzunluğuna ve sesteki sessizliklere göre tahmin edilir.

## İşaretlerin yeri (48 varyant)

Kalın kısım işaretli kelimeden başlar. "`?` cümle" = o varyanttaki soru cümlesi sayısı.

| segment | varyant | kelime no | işaretli yer | `?` cümle |
|---|---|---|---|---|
| bees 1 | standard | 35 | çiçek tarlasının **hem yönünü hem** … | 0 |
| bees 1 | short_summary | 5 | besin kaynaklarının **yönünü ve uzaklığını** … | 0 |
| bees 1 | question | 22 | besin kaynağının **hem yönünü hem** … | 1 |
| bees 1 | surprising_fact | 23 | hareketleriyle besinin **yönünü ve uzaklığını** … | 1 |
| bees 2 | standard | 49 | arının üzerindeki **çiçek kokusunu takip** … | 0 |
| bees 2 | short_summary | 13 | diğer arılar **çiçek kokusunu izleyerek** … | 0 |
| bees 2 | question | 31 | arının üzerindeki **çiçek kokusunu izleyerek** … | 1 |
| bees 2 | surprising_fact | 26 | tüylerine sinen **çiçek kokusunu takip** … | 0 |
| bees 3 | standard | 46 | yürüyüş sırasında **karnını salladığı sürenin** … | 0 |
| bees 3 | short_summary | 14 | düz yürüyüşte **karnını sallama süresi** … | 0 |
| bees 3 | question | 19 | sırasında arının **karnını titreştirme süresi** … | 1 |
| bees 3 | surprising_fact | 15 | düz hatta **karnını ne kadar** … | 0 |
| bees 4 | standard | 17 | petek üzerinde **yukarı doğru yapılan** … | 0 |
| bees 4 | short_summary | 2 | Dikey petekte **yukarı yön güneşi** … | 0 |
| bees 4 | question | 15 | petekte tam **yukarı yön güneşi** … | 1 |
| bees 4 | surprising_fact | 10 | petekte tam **yukarı yürümek güneşe** … | 0 |
| bees 5 | standard | 33 | dans sırasında **kanatlarını titreştirerek çıkardığı** … | 0 |
| bees 5 | short_summary | 5 | kalitesini gösterir; **kanat titreşimleriyle üretilen** … | 0 |
| bees 5 | question | 14 | Kâşif arı **kanatlarıyla düşük frekanslı** … | 1 |
| bees 5 | surprising_fact | 8 | Karanlık kovanda **kanat titreşimleriyle yayılan** … | 0 |
| bees 6 | standard | 45 | tüm koloni **en güçlü dansla** … | 0 |
| bees 6 | short_summary | 11 | dans eder; **en çok destek** … | 0 |
| bees 6 | question | 22 | toplar ve **en çok arının** … | 1 |
| bees 6 | surprising_fact | 22 | durur ve **tüm koloni tek** … | 0 |
| volcanoes 1 | standard | 32 | taşlardan daha **hafif hale gelir.** … | 0 |
| volcanoes 1 | short_summary | 8 | çevresindeki taşlardan **hafif olduğu için** … | 0 |
| volcanoes 1 | question | 21 | kayaçlardan daha **hafif olduğu için** … | 1 |
| volcanoes 1 | surprising_fact | 20 | kayalardan daha **hafif olduğu için** … | 0 |
| volcanoes 2 | standard | 21 | ve alttaki **basınç düşer. Basıncın** … | 0 |
| volcanoes 2 | short_summary | 4 | birbirinden uzaklaştığında **basınç düşer, manto** … | 0 |
| volcanoes 2 | question | 14 | birbirinden uzaklaştığında **basınç düşer, eriyen** … | 1 |
| volcanoes 2 | surprising_fact | 13 | birbirinden ayrıldıkça **basınç düşer ve** … | 0 |
| volcanoes 3 | standard | 32 | Avrasya levhalarının **tam ayrılma çizgisi** … | 0 |
| volcanoes 3 | short_summary | 12 | iki levhanın **ayrılma sınırında yer** … | 0 |
| volcanoes 3 | question | 17 | Avrasya levhalarının **ayrılma çizgisindeki İzlanda** … | 1 |
| volcanoes 3 | surprising_fact | 7 | kıta levhasının **tam ortasında ikiye** … | 0 |
| volcanoes 4 | standard | 34 | açığa çıkan **su, üstteki sıcak** … | 0 |
| volcanoes 4 | short_summary | 7 | levhasının taşıdığı **su kayaçların erimesini** … | 0 |
| volcanoes 4 | question | 16 | levhadan çıkan **su üstteki sıcak** … | 1 |
| volcanoes 4 | surprising_fact | 14 | gizli tetikleyici **sudur. Derine batan** … | 0 |
| volcanoes 5 | standard | 24 | yükselen bu **sabit ısı kaynağı** … | 0 |
| volcanoes 5 | short_summary | 3 | sınırlarından uzaktaki **sabit sıcak noktalar** … | 0 |
| volcanoes 5 | question | 13 | adalar oluşur? **Sabit bir sıcak** … | 1 |
| volcanoes 5 | surprising_fact | 14 | sıcak nokta **sabit kalırken üzerindeki** … | 0 |
| volcanoes 6 | standard | 33 | yoğun magma **gazı içinde hapsederek** … | 0 |
| volcanoes 6 | short_summary | 11 | yoğun magma **gazı hapsederek patlamalı** … | 0 |
| volcanoes 6 | question | 17 | yoğun magma **gazı içinde hapsedip** … | 1 |
| volcanoes 6 | surprising_fact | 14 | yoğun magma **gaz kabarcıklarını hapsederek** … | 0 |

## Varyant başına ifade sayısı (12 segment toplamı)

| varyant | neutral_speaking | curious | listening | surprised | pleased |
|---|---|---|---|---|---|
| standard | 12 | 0 | 0 | 12 | 12 |
| short_summary | 12 | 0 | 0 | 12 | 12 |
| question | 12 | 12 | 12 | 12 | 12 |
| surprising_fact | 12 | 1 | 0 | 12 | 12 |

Not: A koşulu yalnızca `standard` çalar. B'de uyarlanan bölümler başka varyant çalar;
"question" varyantı kendi sorusu yüzünden fazladan `curious` + `listening` getirir, kural
iki koşulda aynıdır ama sayılar stratejiye göre farklılaşabilir. Bu fark
`scripts/check_session_log.py` tarafından koşul başına raporlanır (docs/DEVIATIONS.md).

## İşaret değiştirmek

1. `content/topics.json`'da `{surprise}`'ı başka bir kelimenin önüne taşıyın (her varyantta bir tane).
2. `python -m pytest tests/test_stage5_robot.py` (tek işaret kuralı, temiz metin).
3. Bu dosyadaki tabloyu güncelleyin.
