INFO: [compiled_model.cc:1277] Flatbuffer model initialized directly from incoming litert model.
  8467/8467 klip, 82.5 dk, kalan ~0 dkk
Bitti: C:\Users\GAMING\Desktop\HRI-AID466\analysis_out\daisee\daisee_seconds.csv

(hri) C:\Users\GAMING\Desktop\HRI-AID466>python scripts/daisee_train.py --labels C:\Users\GAMING\Desktop\DAiSEE\Labels\AllLabels.csv --target engagement --write-config config/daisee.yaml
8924 klip, 112 kisi, hedef engagement: 516 pozitif (5.8%)
GroupKFold (5 kat, kisi-ayrik) AUC: ogrenilen 0.697 (katlar 0.65, 0.61, 0.70, 0.74, 0.80)  |  config agirliklari 0.671
Resmi ayirim (Train+Validation -> Test) AUC: 0.750  |  config agirliklari 0.748

DAiSEE agirliklari (klip ortalamasi uzerinde; pozitif = ilgisizlik kaniti):
  gaze_off     +1.716   (config +4.00)
  head         +0.042   (config +0.80)
  eyes         +0.582   (config +0.80)
  yawn         +0.045   (config +1.50)
  fidget       +0.121   (config +0.40)
  gaze_disp    +0.535   (config +0.40)
  nod          +0.504   (config -1.00)
  smile        -0.227   (config -0.30)
  lean_in      -0.222   (config -0.20)
  lean_back    -0.010   (config +0.30)
  talking      +0.224   (config +0.00)
  blink_rate   +0.000   (config +0.00)
  blink_dur    +0.000   (config +0.00)
  brow_down    -0.012   (config +0.00)
  brow_up      +0.473   (config +0.00)
  no_face      +0.071   (config +0.00)

perception.evidence.weights (bias config'tekinde kalsin; fit_evidence.py / pilot ile ayarlayin):

weights: {gaze_off: 1.716, head: 0.042, eyes: 0.582, yawn: 0.045, fidget: 0.121, gaze_disp: 0.535,
  nod: 0.504, smile: -0.227, lean_in: -0.222, lean_back: -0.01, talking: 0.224, blink_rate: 0.0,
  blink_dur: 0.0, brow_down: -0.012, brow_up: 0.473}

Yazildi: config/daisee.yaml  ->  python scripts/evaluate_detectors.py "data/scripted/*_ticks.csv" --config config/daisee.yaml

(hri) C:\Users\GAMING\Desktop\HRI-AID466>python scripts/daisee_train.py --labels C:\Users\GAMING\Desktop\DAiSEE\Labels\AllLabels.csv --target boredom
8924 klip, 112 kisi, hedef boredom: 2252 pozitif (25.2%)
GroupKFold (5 kat, kisi-ayrik) AUC: ogrenilen 0.604 (katlar 0.57, 0.58, 0.67, 0.61, 0.62)  |  config agirliklari 0.576
Resmi ayirim (Train+Validation -> Test) AUC: 0.572  |  config agirliklari 0.565

DAiSEE agirliklari (klip ortalamasi uzerinde; pozitif = ilgisizlik kaniti):
  gaze_off     +1.282   (config +4.00)
  head         +0.074   (config +0.80)
  eyes         +0.251   (config +0.80)
  yawn         +0.014   (config +1.50)
  fidget       +0.083   (config +0.40)
  gaze_disp    +0.151   (config +0.40)
  nod          +0.491   (config -1.00)
  smile        -0.281   (config -0.30)
  lean_in      -0.164   (config -0.20)
  lean_back    -0.112   (config +0.30)
  talking      +0.296   (config +0.00)
  blink_rate   +0.000   (config +0.00)
  blink_dur    +0.000   (config +0.00)
  brow_down    -0.068   (config +0.00)
  brow_up      +0.257   (config +0.00)
  no_face      -0.032   (config +0.00)

perception.evidence.weights (bias config'tekinde kalsin; fit_evidence.py / pilot ile ayarlayin):

weights: {gaze_off: 1.282, head: 0.074, eyes: 0.251, yawn: 0.014, fidget: 0.083, gaze_disp: 0.151,
  nod: 0.491, smile: -0.281, lean_in: -0.164, lean_back: -0.112, talking: 0.296, blink_rate: 0.0,
  blink_dur: 0.0, brow_down: -0.068, brow_up: 0.257}

8924 klip, 112 kişi, kişi-ayrık 5 kat CV


(hri) C:\Users\GAMING\Desktop\HRI-AID466>python scripts/daisee_train.py --labels C:\Users\GAMING\Desktop\DAiSEE\Labels\AllLabels.csv --target engagement --no-extra
8924 klip, 112 kisi, hedef engagement: 516 pozitif (5.8%)
GroupKFold (5 kat, kisi-ayrik) AUC: ogrenilen 0.697 (katlar 0.65, 0.61, 0.70, 0.74, 0.80)  |  config agirliklari 0.671
Resmi ayirim (Train+Validation -> Test) AUC: 0.750  |  config agirliklari 0.748

DAiSEE agirliklari (klip ortalamasi uzerinde; pozitif = ilgisizlik kaniti):
  gaze_off     +1.712   (config +4.00)
  head         +0.042   (config +0.80)
  eyes         +0.582   (config +0.80)
  yawn         +0.044   (config +1.50)
  fidget       +0.121   (config +0.40)
  gaze_disp    +0.535   (config +0.40)
  nod          +0.508   (config -1.00)
  smile        -0.227   (config -0.30)
  lean_in      -0.222   (config -0.20)
  lean_back    -0.010   (config +0.30)
  talking      +0.224   (config +0.00)
  blink_rate   +0.000   (config +0.00)
  blink_dur    +0.000   (config +0.00)
  brow_down    -0.012   (config +0.00)
  brow_up      +0.473   (config +0.00)

perception.evidence.weights (bias config'tekinde kalsin; fit_evidence.py / pilot ile ayarlayin):

weights: {gaze_off: 1.712, head: 0.042, eyes: 0.582, yawn: 0.044, fidget: 0.121, gaze_disp: 0.535,
  nod: 0.508, smile: -0.227, lean_in: -0.222, lean_back: -0.01, talking: 0.224, blink_rate: 0.0,
  blink_dur: 0.0, brow_down: -0.012, brow_up: 0.473}


(hri) C:\Users\GAMING\Desktop\HRI-AID466>