# Tespit algoritması (perception.detector: hmm) ve geliştirme araçları

Bu belge kural tabanlı skora (`perception.detector: rule`, varsayılan) seçenek olarak eklenen
olasılıksal dedektörü, robot bağlamını, canlandırma (acted) oturumlarını ve bunları
değerlendiren/öğrenen betikleri anlatır. **Varsayılan davranış değişmedi**: config'te
`detector: rule` ve `strategy_order: rotate` kaldıkça oturumlar önceki gibi çalışır; yalnızca
loglara yeni sütunlar eklenir.

## 1. Mimari

```
kare -> FeatureExtractor -> SecondWindow (1 sn)  --+--> rule: EngagementScorer (eski skor, instant_rule olarak hep loglanır)
                                                   |
                                                   +--> hmm: EvidenceModel --(logit l_t)--> HMMFilter --> score
                                                              ^ robot bağlamı (question_window / post_event / speaking / idle)
```

* **Yeni 1-sn sinyalleri** (`src/perception/window.py`): `iod` (göz arası mesafe / görüntü
  genişliği: öne/arkaya eğilme), `smile`, `nod` (2 sn'de ≥ 2 salınım, pitch yaw'dan fazla oynuyor),
  `nod_energy`, `blink_rate` (30 sn, kırpma/dk), `blink_dur_mean`, `gaze_disp` (5 sn bakış dağılımı).
  Hepsi kalibrasyonda kişisel μ/σ alır (`calibration.FEATURES`), loglanır, kural skoruna girmez.
* **Kanıt modeli** (`src/perception/evidence.py`): bir saniyenin "ilgisiz görünme" logiti
  `l = bias + Σ w_k · f_k`. Özellikler kalibrasyona göre z-skorları (yalnızca baseline'dan sapma
  yönü sayılır). Ağırlıklar `perception.evidence.weights`.
* **Robot bağlamı**: ana döngü her karede robotun metne bağlı ifadesinden bağlamı çıkarır
  (`run_session._robot_context`): soru sonrası dinleme duraklaması ve `context_tail_s` (3 sn)
  sonrası `question_window`; curious/surprised ifadesinden `post_event_s` (2 sn) sonrası
  `post_event`; aksi halde `speaking` / `idle`. Bağlam kurallarındaki çarpanlar o anda ağırlıkları
  değiştirir: soru penceresinde başka yere bakmak/düşünmek daha az, konuşmak (çene) ilgisizlik
  sayılmaz; olaydan sonra baş sallama/gülümseme daha çok ilgi kanıtıdır. Bağlam her tick'e yazılır.
* **HMM** (`src/perception/hmm.py`): 3 durum (ilgili / kayıyor / kopmuş), Student-t emisyonlar
  (tek uç saniye durumu çeviremez), çevrimiçi ileri filtre. `score = P(ilgili) + 0,5·P(kayıyor)`:
  politika (8 sn < 0,4) aynen çalışır. Yüz yok + face-lost kuralı → `away_p` (0,95) kanıtı;
  geçersiz saniye → sadece tahmin adımı. `forecast_p` = 10 sn sonra P(kopmuş) (`A^10`).
* Loglanan yeni sütunlar (ticks): `context, instant_rule, evidence_p, p_engaged, p_drifting,
  p_disengaged, forecast_p, label, label_transition` ve yukarıdaki ham sinyaller. `rule`
  modunda HMM sütunları boş kalır.

## 2. Strateji rastgeleleştirme (IPS için)

`policy.strategy_order: random` → uyarlama stratejisi, bir öncekinden farklı olanlar arasından
eşit olasılıkla seçilir; seçim olasılığı `p` `adaptation_triggered` olayına yazılır
(`order=random;p=0.5`). `python scripts/analyze_adaptations.py --ips` her strateji için
"hep bu strateji kullanılsaydı" skor değişimini IPS ve SNIPS ile, kişi bazlı bootstrap
aralığıyla tahmin eder. `rotate` (eski) modda p = 1 ve tahmin sıra etkisiyle yanlıdır.
Ana deneyde hangisinin kullanılacağına pilot sonrası karar verilir; karar `DEVIATIONS.md`'ye yazılır.

## 3. Canlandırma oturumları (etiketli veri)

```
python scripts/run_session.py --participant ACT01 --sequence 1 --scripted protocols/acted_v1.yaml
```

Tek blok, koşul A (uyarlama yok), anket yok. Ekranın üstünde zamanlı talimat çıkar (bip ile):
60 sn dinle → 20 telefon → 20 dinle → 20 yana bak → 20 uykulu → 20 düşün (ilgili sayılır) →
20 sesli cevap ver (ilgili) → 30 arkaya yaslan → 40 dinle (~4 dk + 30 sn kalibrasyon). Her
tick'e adımın etiketi, her adım başına `script_step_start` olayı yazılır; ilk 3 sn geçiş
(`label_transition = 1`) değerlendirme dışı. Loglar `data/scripted/`. "thinking" ve "answering"
zor negatiflerdir: iyi bir dedektör burada düşmemeli.

## 4. Betikler (çıktılar `analysis_out/`, git'e girmez)

| Betik | Ne yapar |
|---|---|
| `evaluate_detectors.py "data/scripted/*_ticks.csv"` | Her oturumu rule / hmm / hmm_noctx (ve `--variant` ile eklenenler) olarak yeniden oynatır. AUC, etiket başına AUC, etiket başına ortalama skor ve eşik altı %, eşiğe ve bayrağa kadar gecikme, kaçan episod, dakikada yanlış alarm, ECE, 10 sn tahmin AUC'si. `report.md`, `roc.png`, `timeline_<ID>.png` |
| `fit_evidence.py "data/scripted/*_ticks.csv"` | Kanıt ağırlıklarını lojistik regresyonla öğrenir; kişi-dışarı (LOPO) AUC'yi config ağırlıklarıyla karşılaştırır; `perception.evidence` bloğu basar (`--write-config`) |
| `fit_hmm.py --supervised "data/scripted/*"` | HMM emisyonlarını (means/scales) etiketli saniyelerden |
| `fit_hmm.py "data/validation/*" "data/study/*"` | Geçiş matrisini doğal oturumlardan EM (Baum-Welch, Student-t) ile; `--fix-emissions` |
| `calibration_report.py "data/scripted/*"` | evidence_p, p_disengaged ve 1−skor için güvenilirlik diyagramı, ECE, Brier; LOPO Platt ölçekleme ve karşılık gelen config değişikliği |
| `analyze_adaptations.py --ips` | Strateji karşılaştırması (bkz. §2) |
| `daisee_extract.py <DAiSEE>` | DAiSEE videolarını bizim hattımızdan geçirip saniye başı sinyal CSV'si yazar (devam ettirilebilir, `--workers`) |
| `daisee_train.py --labels <DAiSEE>/Labels/AllLabels.csv` | Kişi bazlı normalizasyon, klip özellikleri, GroupKFold (kişi-ayrık) ve resmi Train→Test AUC'si; ağırlıkları "ön bilgi" olarak verir |

Her betikte `--synthetic N`: araçların çalıştığını görmek için **sentetik** oturum üretir.
Sentetik sonuçlar dedektör hakkında hiçbir şey söylemez.

## 5. Önerilen sıra

1. 3 ekip üyesi × 2 canlandırma oturumu (farklı gün/ışık) → `evaluate_detectors.py` (varsayılan ağırlıklarla).
2. `fit_evidence.py` (LOPO AUC config'ten iyiyse ağırlıkları al) → `fit_hmm.py --supervised` →
   `calibration_report.py` → tekrar `evaluate_detectors.py`.
3. (İsteğe bağlı) DAiSEE: `daisee_extract.py` → `daisee_train.py --write-config config/daisee.yaml`
   → `evaluate_detectors.py ... --config config/daisee.yaml` (transfer testi).
4. Pilot (`--validation`): `replay.py` ile rule ve hmm skorlarının bölüm puanlarıyla
   Spearman ρ'su (Claim 0: ρ ≤ −0,4) → `fit_hmm.py data/validation/*` (geçişler).
5. **Dondurma:** `perception.detector`, ağırlıklar, HMM ve `strategy_order` kararını
   commit'leyin, etiketleyin (`git tag detector-frozen-v1`) ve ana deneyde değiştirmeyin.

Aynı kişilerin verisiyle hem öğrenip hem değerlendirmek iyimser sonuç verir: rapor edilen sayılar
LOPO olanlar olmalı; pilot katılımcıları ana deneye alınmamalı.
