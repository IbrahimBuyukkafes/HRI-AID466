# Proposal'dan sapmalar

Bu dosya, `AID466_Term_Project_Proposal.pdf`'te yazılandan farklı uygulanan her şeyi
listeler: **ne** değişti, **neden**, hangi **config anahtarı** ile açılıp kapandığı.
Pilot öncesi yapılan algoritma değişikliklerinin hepsi config'ten geri alınabilir; eski
davranış her zaman bir seçenek olarak duruyor. `scripts/replay.py` aynı kayıt üzerinde
eski ve yeni ayarları karşılaştırır. Her oturumun `settings` olayı o oturumda hangi
varyantın çalıştığını loglar.

Değişmeyenler (tasarımın çekirdeği): iki koşul (A sabit, B uyarlamalı), dört dengeleme
sırası, iki konu, dört anlatım stratejisi, eşik 0,40, 8 sn düşük skor, 20 sn bekleme,
segment sınırında karar, 30 sn kalibrasyon, ham görüntü/ses kaydı yok. A ile B arasında
uyarlama dışında fark yok: robota eklenen her davranış (ifadeler, ağız, bakış) iki koşulda
aynı kurallarla çalışır.

---

## 0. Pilot öncesinden kalan uygulama farkları

| Ne | Neden | Config / yer |
|---|---|---|
| Yüz ve AU'lar için py-feat ve solvePnP yerine MediaPipe Face Landmarker (478 nokta, blendshape'ler, dönüşüm matrisi) | Tek model; CPU'da gerçek zamanlı (15 fps); baş pozu doğrudan matristen | `src/perception/landmarks.py` |
| AU'lar FACS AU yoğunlukları değil, MediaPipe blendshape'leri (`au_jawOpen`, `au_eyeBlink*`, `au_brow*`) | py-feat kullanılmadığı için | `src/perception/calibration.py` `AU_BLENDSHAPES` |
| Bölüm süreleri: standard varyantlar 24,9–28,3 sn (ortalama arılar 26,6, volkanlar 26,1) | Proposal 30–45 sn diyor; metinler kısa yazıldı. Bölüm kısa olunca uyarlama daha sık sınıra denk gelir ama 8 sn + bekleme süresi bölümün büyük kısmını kaplar (bkz. §2c) | `content/topics.json` |
| Tanıtım sesi 20,6 sn, kalibrasyon 30 sn: ses bitince robot kalibrasyon bitene kadar sessiz bekler | Kalibrasyonun tamamı aynı ekran koşulunda olsun | `session.intro_audio` |

## 1. Algı (Aşama 1)

| Ne | Neden | Config anahtarı |
|---|---|---|
| **Yüz kaybı = ekrandan uzak.** Yüz en az 2 sn görünmezse o saniyeler skor 0, `away = 1` sayılır (proposal: "yüz olmayan saniyeler atılır") | Ekrandan bakışını tamamen çeviren ya da kalkan kişi en sıkılmış durumdur; "veri yok" saymak tam bu anı uyarlamadan saklıyordu. 2 sn'den kısa kayıplar (göz kırpma, kısa model hatası) hâlâ "veri yok". Kalibrasyon sırasında uygulanmaz; hiç kare gelmeyen saniye (kamera sorunu) NaN kalır | `perception.face_lost_as_disengaged` (eski: `false`), `perception.face_lost_min_s` |
| **Kalibrasyon tabanı robust:** μ = medyan, σ = 1,4826·MAD (proposal: ortalama ve standart sapma) | 30 sn içindeki bir esneme ya da kısa bakış kaçırma ortalama/SD'yi bozuyor ve z-skorlarını sıkıştırıyordu | `perception.baseline_stat: robust` (eski: `mean`) |
| **jawOpen, eyeBlink ve kaş AU'ları skora girmiyor**, yalnızca loglanıyor; kalan ağırlıklar yeniden normalize | Konuşan/dinleyen kişide ağız ve kaş hareketi sıkılmayla değil anlatıma tepkiyle ilgili; göz kırpma zaten PERCLOS'ta. Hangi AU'ların skora gireceği validasyon verisiyle (`fit_weights.py`) belirlenecek | `scored_aus: []` (anahtar silinirse eski davranış: hepsi) |
| İris oranı göz köşeleri doğrusu üzerine **izdüşüm** ile (proposal/eski: yalnızca x) | Baş yana eğikken (roll) x-oranı yanlış bakış veriyordu | `perception.iris_ratio: projection` (eski: `x_only`) |
| **Kıpırdanma = rijit yüz noktalarının hızı** (alın, burun kökü, elmacık; 24 nokta), saniyede yüz genişliği cinsinden; σ tabanı buna göre | Eski ölçü tüm noktaların kareler arası yer değiştirmesiydi: konuşma ve mimik (ağız, kaş) kıpırdanma sayılıyordu ve kare hızına bağlıydı | `perception.fidget_mode: rigid_velocity` (eski: `legacy`), `perception.sigma_floor.fidget` |

## 2. Tepki süresi (Aşama 2)

| Ne | Neden | Config anahtarı |
|---|---|---|
| **EWMA düzleştirme** (τ = 4 sn) yerine 8 sn hareketli ortalama | Ani düşüşe ~1 sn daha hızlı tepki; geçmiş saniyeler yumuşak unutulur. Eşiğe yakın gürültülü skorlarda biraz daha oynak (bkz. tablo) | `perception.smoothing: ewma`, `perception.ewma_tau_s` (eski: `moving_average`, `smoothing_sec: 8`) |
| **Sızdıran sayaç:** eşik üstü bir saniye sayacı sıfırlamaz, 1 sn azaltır; sayaç `low_duration_s` ile sınırlı; bayrak yalnızca düşük bir saniyede kalkar (proposal: "8 sn kesintisiz") | Ekrana arada bir kısa bakan ama genel olarak ilgisiz kişide sayaç hiç 8'e ulaşmıyordu (aralıklı senaryoda eski kural hiç uyarlamadı, yeni 22 sn). Uzun iyi dönem sayacı yine 0'a indirir | `policy.counter: leaky` (eski: `reset`) |
| `scripts/estimate_latency.py`: simülasyonla düşüş → bayrak → uyarlama süreleri | Değişikliklerin etkisini pilot öncesi görmek | — |

Düşüş → bayrak (sn), `estimate_latency.py`:

| ayar | ani | kademeli | gürültülü | eşiğe yakın | aralıklı |
|---|---|---|---|---|---|
| eski MA8 + reset | 13,0 | 24,0 | 13,4 | 15,6 | yok |
| EWMA + reset | 12,0 | 24,0 | 13,1 | 17,5 | yok |
| MA8 + leaky | 13,0 | 24,0 | 13,4 | 15,2 | 22,0 |
| yeni EWMA + leaky | 12,0 | 24,0 | 13,1 | 16,6 | 22,0 |

Düşüşten uyarlanmış bölümün başlamasına: ani düşüşte ~24–25 sn (eski 25,5), kademelide
~37 sn, eşiğe yakında ~28–30 sn. Düşüşlerin ~%23–33'ünde blokta sınır kalmadan blok biter.
Asıl gecikmeyi `low_duration_s` ve bölüm sınırını bekleme belirliyor; bu iki değer proposal'daki
gibi bırakıldı.

## 3. Ölçüm ve doğrulama (Aşama 3)

| Ne | Neden | Config / yer |
|---|---|---|
| `--validation` modu: her bölümden sonra 1–5 sıkılma puanı, gözlemci tuşu G | Claim 0 (detektör geçerliliği) için etiket. Puanlama ekranında politika beslenmez | `run_session.py --validation` |
| **Puanlamadan sonra düzleştirme sıfırlanır** ve yalnızca puanlamadan sonra biten pencereler politikayı besler | Puanlama ekranındaki saniyeler anlatım değil; blok başındaki kuralın aynısı | — |
| Kalibrasyon E ortalaması / SD'si loglanır; isteğe bağlı **kişisel eşik** = μ_E − k·σ_E (sınırlar içinde) | Kişiler arası taban farkı; varsayılan proposal'daki sabit 0,40 | `policy.threshold_mode: fixed` (seçenek `personal`), `threshold_k`, `threshold_min`, `threshold_max` |
| `scripts/replay.py`: kayıttan skoru ve politikayı başka ayarlarla yeniden hesaplar | Ayar karşılaştırması, Claim 0 (Spearman ρ ≤ −0,4; point-biserial) | — |
| `scripts/fit_weights.py`: LOPO lojistik regresyon, AUC, önerilen ağırlıklar | Ağırlıkları veriyle seçmek; config'e asla otomatik yazmaz | — |

Replay yaklaşımları: bölüm sınırları logdaki zamanlarla alınır; `away` logdaki ardışık
`face_ratio == 0` pencerelerinden türetilir; kare bazlı sinyaller (ör. kişisel k_h) logda
olmadığından replay'de logdaki saniye değerleri kullanılır; mock loglarda yalnızca politika
yeniden oynatılır. Eski ayarlarla kaydedilmiş T10, "eski" preset ile r = 1,00 veriyor.

## 4. Bakış ve göz (Aşama 4)

| Ne | Neden | Config anahtarı |
|---|---|---|
| **Birleşik bakış:** yatay `gaze_h = (yaw − yaw0) + k_h·(oran − oran0)`, dikey `gaze_v` aynı şekilde (göz kapağı oranıyla); ekrana bakıyor = \|gaze_h\| < 20°, \|gaze_v\| < 15° | Eski kural baş pozu ve iris oranını ayrı eşiklerle değerlendiriyordu: başını çevirip gözüyle ekrana bakan kişi "bakmıyor" sayılıyordu. Loglarda işaret doğrulandı (başını çevirirken corr(yaw, oran) = +0,93; telafi ederken eğim ≈ −53) | `perception.gaze_model: combined` (eski: `legacy`), `gaze_k_h: 70`, `gaze_k_v: 60`, `thresholds.gaze_h_max_deg`, `gaze_v_max_deg` |
| k_h kişisel: kalibrasyonun ilk 5 sn'sinde baş hareket ettiyse ve göz telafi ettiyse oradan ölçülür (n ≥ 30 kare, yaw SD ≥ 1°, corr ≤ −0,3, 30–200 arası), yoksa 70 | Kişiden kişiye göz/baş oranı farkı | (otomatik; kalibrasyon metninde "k_h N (kisisel)") |
| **PERCLOS = 0,5 sn'den uzun kapanmalar** (göz kırpmalar sayılmaz); ayrıca kayan 30 sn PERCLOS loglanır | Klasik PERCLOS 1 sn'lik pencerede her göz kırpmayı "kapalı göz" sayıyordu; yorgunluk/uyuklama işareti uzun kapanmalardır | `perception.eyes_feature: perclos_long` (eski: `perclos`; seçenek `perclos_30s`), `perclos_min_closure_s`, `perclos_window_s` |

## 5. Robot (Aşama 5)

Emre Elmas'ın modül yapısı korundu; eklemeler aynı sınıflara yapıldı.

| Ne | Neden | Config anahtarı |
|---|---|---|
| **Harfe göre ağız (viseme):** a geniş; e, i, ı yayvan yarı açık; o, ö, u, ü yuvarlak; m, b, p kapalı; f, v alt dudak-diş; diğer ünsüzler yarı açık. Kelime zamanları edge-tts WordBoundary'den (`<ses>.timing.json`), açıklık ses şiddetiyle ölçeklenir, kelimeler arasında ağız kapanır. Zamanlama yoksa: ses şiddeti + spektral merkez | Sadece ses şiddetine göre açılan elips konuşmayla zayıf eşleşiyordu | `robot.mouth: visemes` (eski: `legacy`) |
| Zamanlama dosyaları mevcut mp3'ler **değiştirilmeden** üretildi (`generate_audio.py --timing-only`): metin bellekte yeniden sentezlenir, süre mevcut dosyayla 150 ms içinde eşleşirse yazılır. 48/48 eşleşti | Ses dosyaları deneyin malzemesi; ffmpeg olmadığı için soru varyantları yeniden üretilemezdi | — |
| **Kaşlar, göz boyu, göz bebekleri, baş eğme ve sallama**, 0,22 sn yumuşak geçiş | İfade gösterebilmek | `robot.expressions` (`false` = eski yüz) |
| **Metne bağlı ifadeler:** `?` cümlesi → curious; ardındaki ≥ 1,5 sn sessizlik → listening; `{surprise}` işareti → surprised (0,9 sn, ilk 0,3 sn "O" ağız); bölüm sonu → pleased (eski robotun gülümsemesi) | Robotun sosyal varlığı; stratejiye değil metne bağlı, böylece kural iki koşulda aynı | `robot.expressions` |
| Her segmentin **dört varyantına da** (standard dahil) aynı çekirdek bilgi üzerinde birer `{surprise}` işareti | A (hep standard) ile B aynı sayıda "şaşırma" görsün | `content/topics.json`, `docs/expression_markup.md` |
| listening eşiği 1,5 sn (1,0 değil) | Retorik bir sorudan sonraki doğal cümle arası 1,15 sn ölçüldü (arılar 1 surprising_fact); dinleme yalnızca question varyantının bilinçli 3 sn'lik duraklamasında (ortalama 4,2 sn) olsun | `src/robot/markup.py` `LISTEN_MIN_MS` |
| **İfade sayısı koşullar arasında farklılaşabilir:** kural aynı, ama question varyantı kendi sorusu yüzünden +1 curious +1 listening getirir (bölüm başına curious+listening+surprised: standard 1, short_summary 1, question 3, surprising_fact 1,08). A–B farkı `check_session_log` ile raporlanır | Metne bağlılık kuralının doğal sonucu; question stratejisinin kendisi soru sormak | `check.expression_rate_diff_max` |
| **Gözler katılımcıyı izler:** algı thread'inden düzleştirilmiş yüz merkezi (loglanmaz); ham kamera görüntüsü aynalanmamış kabul edilir; yüz yokken ve `--mock`'ta ortaya bakar | Ortak dikkat / sosyal varlık | `robot.gaze_follow`, `robot.gaze_mirrored`, `robot.gaze_gain` |
| `expression_start` olayı (tür, bölüm, strateji, kelime no) | İfadelerin analizde kontrol edilebilmesi | — |
| `--static`: ifade, bakış takibi ve viseme yok, ses çalar; `settings` olayında `expressions=0` | Proposal Sec. 8 yedek planı | `--static` |
| **Tanıtım sesi takılması:** neden, "hazır" sinyalinin ilk kamera karesinde verilmesiydi: modelin ilk çıkarımları (yükleme, delege başlatma) tanıtım sesiyle aynı anda CPU'yu meşgul ediyordu; ayrıca tanıtımın dudak senkron verisi ses başlarken çözülüyordu ve pygame karıştırıcısı varsayılan küçük tamponla (512) çalışıyordu. Çözüm: 15 ısınma karesi modelden geçirilip atılmadan "hazır" denmiyor ("Kamera açılıyor..." ekranında), tanıtımın verisi önceden yükleniyor, tampon 2048 | Kalibrasyonun başında ses takılıyordu | `perception.warmup_frames` (eski: 0), `session.audio_buffer` |
| Statik robot görseli (`assets/robot_static.png`) mevcut dosya olarak kalıyor; silinirse yeni yüzle (kaş ve göz bebeği dahil) yeniden çizilir | — | `session.static_image` |

## 6. Analiz ve kontrol koşulu (Aşama 6)

| Ne | Neden | Config / yer |
|---|---|---|
| `scripts/analyze_adaptations.py`: her bölüm sınırında ±10 sn skor ve anlık skor, stratejiye göre; "bayrak var ama uyarlama yok" grubu ve sıradan sınırlar referans | Manipülasyon kontrolü; bayrak sonrası skor zaten yükselebilir (ortalamaya dönüş), bu yüzden karşılaştırma grubu gerekli | — |
| `check_session_log.py` ekleri: blok içi taban kayması (ilk/son 30 sn medyanı, kalibrasyon robust SD biriminde), `away` oranı, A–B ifade sayısı, doğrulama modunda eksik puan; doğrulama modunda bölüm geçiş süresi kontrol edilmez (arada puanlama ekranı var) | Pilot verisinin kalitesini oturumdan hemen sonra görmek | `check.drift_window_s`, `drift_warn_sd`, `away_warn_ratio`, `expression_rate_diff_max` |
| **Yoked C:** `--yoked-from data/<ID>_events.csv` ile seçilen sıradaki B blokları C olarak çalışır ve kaynak katılımcının B uyarlamalarını (aynı bölüm, aynı strateji) katılımcının ilgisinden bağımsız tekrar oynatır. Dört sıraya eklenmedi | Uyarlamanın etkisini "zamanlama"dan ayırmak: B'de uyarlama sonrası yükseliş, aynı noktada ama ilgiden bağımsız yapılan değişiklikle (C) karşılaştırılabilir. Proposal'daki rastgele C aynen duruyor | `policy.c_mode: random` (seçenek `yoked`) |

## 7. Tespit algoritması ve geliştirme araçları (Aşama 7, ayrıntı: `docs/DETECTOR.md`)

| Ne | Neden | Config anahtarı |
|---|---|---|
| Yeni 1-sn sinyalleri: `iod`, `smile`, `nod`, `nod_energy`, `blink_rate`, `blink_dur_mean`, `gaze_disp` (loglanır, kalibrasyonda kişisel μ/σ) | Öne/arkaya eğilme, onay, gülümseme, göz kırpma düzeni ve bakış dağınıklığı proposal'daki "ilgi ipuçları"nın eksik kalanları | `nod_window_s`, `nod_min_deg`, `blink_window_s`, `gaze_disp_window_s`, `sigma_floor.*` |
| **Seçenek:** kanıt modeli (lojistik) + 3 durumlu HMM; `score = P(ilgili) + 0,5·P(kayıyor)` aynı politikaya girer | Sabit ağırlıklı toplam + EWMA yerine olasılık ve zamansal model; tek uç saniyeye dayanıklı; ileriye dönük tahmin (`forecast_p`) | `perception.detector: hmm` (varsayılan `rule` = eski), `perception.evidence`, `perception.hmm` |
| Robot bağlamı (`question_window`, `post_event`, `speaking`, `idle`) her tick'e loglanır; hmm modunda ağırlıkları değiştirir | Soru sonrası düşünürken başka yere bakmak ilgisizlik değil; olay sonrası baş sallama ilgi | `perception.context_tail_s`, `post_event_s`, `perception.evidence.context` |
| **Seçenek:** strateji rastgele (bir öncekinden farklı, eşit olasılık), olasılık loglanır | Stratejilerin etkisini sıra etkisinden ayırmak (IPS) | `policy.strategy_order: random` (varsayılan `rotate` = eski) |
| `run_session --scripted protocols/acted_v1.yaml`: etiketli canlandırma oturumu (tek blok A, anket yok, `data/scripted/`) | Dedektörü ana deneyden önce, ayrı veriyle geliştirmek/değerlendirmek | — |
| Bilinen içerik sorunları (`docs/content_audit.md`): volcanoes soru 8 (Hawaii) yalnızca surprising_fact'te; soru 6'daki %75 ipucu yalnızca surprising_fact'te; uyarlanan varyantlar standard'ın %35–70'i kadar | Quiz ölçümünü koşuldan bağımsız tutmak | düzeltme ana deneyden önce yapılmalı |

Ana deneyde hangi dedektörün ve hangi strateji sırasının kullanılacağı pilot sonrası seçilip
dondurulacak; seçim ve gerekçesi buraya eklenecek.

## Gizlilik

Değişmedi: ham video, görüntü, ses ve landmark koordinatları diske yazılmaz. Yeni eklenen
yüz merkezi (robotun bakışı için iki sayı) yalnızca bellekte tutulur, loglanmaz.
