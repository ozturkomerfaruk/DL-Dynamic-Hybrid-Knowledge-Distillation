# DL-Dynamic-Hybrid-Knowledge-Distillation

> **Temel Araştırma Sorusu:** Büyük bir derin öğrenme modelinin sahip olduğu bilgiyi, daha az parametreye ve hesaplama maliyetine sahip bir modele nasıl aktarabiliriz — ve Teacher'ın tahmin belirsizliğine (Shannon Entropy) göre örnek bazında dinamik ağırlıklandırılan hibrit bir bilgi aktarım mekanizması, bağımsız ve sabit ağırlıklı yöntemlerden daha iyi sonuç verir mi?

Bu depo, **CIFAR-100** üzerinde eğitilen bir **ResNet34 (Teacher)** modelinin bilgisini **MobileNetV2 (Student)** modeline aktaran, üç temel **Knowledge Distillation (KD)** yöntemini (**Response**, **Feature**, **Attention**) ayrı ayrı ve hibrit biçimde (**Fixed Hybrid** vs. **Dynamic Hybrid**) deneysel olarak karşılaştıran uçtan uca bir PyTorch araştırma projesidir.

> [!NOTE]
> **Güncel Proje Durumu:** `Bölüm A` (Teori), `Bölüm B` (Deney ve Veri Tasarımı) ve `Bölüm C — Faz 3` (Geliştirme Ortamı & Apple MPS Kurulumu) tamamlandı. Sıradaki adım **`Faz 4 — CIFAR-100 Veri Altyapısı`** olup henüz başlanmamıştır.

---

## İçindekiler

1. [Proje Tam Olarak Nedir? (Bölüm A — Faz 0)](#1-proje-tam-olarak-nedir-bölüm-a--faz-0)
2. [Deneysel Mimari ve Veri Stratejisi (Bölüm B — Faz 1 & Faz 2)](#2-deneysel-mimari-ve-veri-stratejisi-bölüm-b--faz-1--faz-2)
3. [Şu Ana Kadar Adım Adım Neler Yaptık ve Nasıl Yaptık? (Bölüm C — Faz 3)](#3-şu-ana-kadar-adım-adım-neler-yaptık-ve-nasıl-yaptık-bölüm-c--faz-3)
4. [Dosya ve Klasör Rehberi (Hangi Dosya Ne İşe Yarıyor?)](#4-dosya-ve-klasör-rehberi-hangi-dosya-ne-işe-yarıyor)
5. [Şu An Çalıştırabileceğin Doğrulama Komutları](#5-şu-an-çalıştırabileceğin-doğrulama-komutları)
6. [Proje İlerleme Takibi (Master Checklist)](#6-proje-ilerleme-takibi-master-checklist)

---

## 1. Proje Tam Olarak Nedir? (Bölüm A — Faz 0)

### 1.1. Neden Knowledge Distillation?

Büyük derin öğrenme modelleri karmaşık görsel temsilleri yüksek doğrulukla öğrenebilir, ancak yüksek bellek ve hesaplama gücü gerektirir. Küçük modeller ise hızlı ve hafiftir fakat tek başlarına eğitildiklerinde büyük model kadar başarılı olamayabilirler.

Bu projede iki model kullanıyoruz:

| Rol | Mimari | 100 Sınıfa Uyarlanmış Parametre | Amaç |
| :--- | :--- | :---: | :--- |
| **Teacher (Öğretmen)** | `ResNet34` (ImageNet pretrained → fine-tune) | **~21,3 milyon** | Yüksek temsil kapasiteli bilgi kaynağı; eğitimden sonra dondurulur. |
| **Student (Öğrenci)** | `MobileNetV2` (rastgele başlangıç) | **~2,35 milyon** | Hafif hedef model (**~%89 parametre azalması**, **~9,1× sıkıştırma**). |

> [!IMPORTANT]
> Teacher model ve ara katman eşleştirici **Feature Adapter** katmanları **yalnızca eğitim aşamasında** kullanılır. Eğitim bittiğinde inference (çıkarım) aşamasında yalnızca tek başına **MobileNetV2 Student** çalışır.

### 1.2. Hard Label vs. Soft Target ve Temperature ($T$)

Standart sınıflandırma eğitiminde modele yalnızca **Hard Label** verilir (örneğin `Kedi=1, Köpek=0, Kaplan=0, Araba=0`). Bu etiket, kedinin kaplana ve köpeğe arabadan daha çok benzediği bilgisini doğrudan taşımaz.

Teacher model ise son katmandan ürettiği **logits** değerlerini ($z$) **Temperature ($T$)** parametresiyle yumuşatarak **Soft Target** olasılık dağılımı üretir:

$$p_i^{(T)} = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}$$

- $T = 1$: Standart Softmax.
- $T > 1$: Olasılık dağılımı yumuşar; Teacher'ın ikincil sınıflar hakkındaki ilişki bilgisi (*dark knowledge*) Student'a daha görünür hâle gelir.

### 1.3. Distillation Sırasında Backpropagation Nasıl Çalışır?

```mermaid
flowchart LR
    IMG["Görüntü (64x64 RGB)"] --> T["Teacher Model (ResNet34 — Dondurulmuş)"]
    IMG --> S["Student Model (MobileNetV2 — Eğitilebilir)"]
    T --> TL["Teacher Logits & Ara Feature Map'ler"]
    S --> SL["Student Logits & Ara Feature Map'ler"]
    TL --> DL["Distillation Loss (Response / Feature / Attention / Hybrid)"]
    SL --> DL
    SL --> CL["Classification Loss (Cross-Entropy)"]
    GT["Gerçek Etiket (Hard Label)"] --> CL
    DL --> TOT["Total Loss"]
    CL --> TOT
    TOT --> BP["Backpropagation (Yalnızca Student + Varsa Adapter Güncellenir)"]
```

Teacher'ın parametreleri sabitlenir (`eval()` + `requires_grad = False` + `torch.no_grad()`). Student hem gerçek etiketlerden (**Cross-Entropy**) hem de Teacher'ın bilgisinden (**Distillation Loss**) öğrenir.

---

## 2. Deneysel Mimari ve Veri Stratejisi (Bölüm B — Faz 1 & Faz 2)

### 2.1. Deney Matrisi (`E0` – `E6`)

Bu çalışmada Student mimarisini değiştirmiyoruz; **aynı `MobileNetV2` mimarisi üzerinde** farklı bilgi aktarım stratejilerinin etkisini adil biçimde karşılaştırıyoruz:

| Deney | Model | Eğitim Stratejisi | Temel Rol |
| :---: | :--- | :--- | :--- |
| **E0** | `ResNet34` | Teacher fine-tuning (Cross-Entropy) | Tüm distillation deneylerinin ortak dondurulmuş öğretmeni |
| **E1** | `MobileNetV2` | Normal supervised learning (CE) | **Baseline** — Teacher yardımı olmadan elde edilen taban başarı |
| **E2** | `MobileNetV2` | **Response-Based KD** | Son katman logits dağılımlarını KL Divergence ($T^2 \cdot D_{KL}$) ile aktarır |
| **E3** | `MobileNetV2` | **Feature-Based KD** | Ara katman (`stage2`, `stage3`) feature map'lerini 1×1 Adapter + Cosine Loss ile aktarır |
| **E4** | `MobileNetV2` | **Attention-Based KD** | Kanal kareleri ortalamasından üretilen uzamsal attention haritalarını L2 ile aktarır |
| **E5** | `MobileNetV2` | **Sabit Ağırlıklı Hybrid KD** | Üç kaybı eşit katsayıyla ($w_R=w_F=w_A=1/3$) birleştirir (**kontrol deneyi**) |
| **E6** | `MobileNetV2` | **Dinamik Ağırlıklı Hybrid KD** | Teacher'ın **Shannon Entropy** güven skoruna ($c = 1 - H_n$) göre her görüntü için ağırlıkları uyarlar ($w_R = 0.2 + 0.6c$) |

```mermaid
flowchart TD
    DATA["CIFAR-100 (45k Train / 5k Val / 10k Test)"] --> E0["E0: ResNet34 Teacher (~21.3M)"]
    DATA --> E1["E1: MobileNetV2 Baseline (~2.35M)"]
    E0 --> E2["E2: Response KD"]
    E0 --> E3["E3: Feature KD"]
    E0 --> E4["E4: Attention KD"]
    E0 --> E5["E5: Fixed Hybrid KD"]
    E0 --> E6["E6: Dynamic Hybrid KD"]
    E1 --> CMP["Metrikler (Top-1, Top-5, Macro F1, KRR) + Verimlilik + Grad-CAM"]
    E2 --> CMP
    E3 --> CMP
    E4 --> CMP
    E5 --> CMP
    E6 --> CMP
```

> [!TIP]
> **Adil Karşılaştırma Kuralı:** `E2`–`E6` deneylerinin hiçbiri eğitilmiş `E1` baseline ağırlıkları üzerinden devam ettirilmez. Her Student modeli aynı sabit veri bölümü ve kontrollü başlangıç seed'leri (`42`, `123`, `456`) ile sıfırdan eğitilir.

### 2.2. Veri Kümesi Planı: CIFAR-100 (Faz 2)

- **Toplam:** 60.000 RGB görüntü (`32×32`), **100 fine sınıf** (20 coarse sınıf), her sınıfta 600 görüntü (tam dengeli).
- **Bölme Stratejisi (Fixed Stratified Split, `split_seed=42`):**
  - **Train:** `45.000` görüntü (sınıf başına `450` — %75)
  - **Validation:** `5.000` görüntü (sınıf başına `50` — %8,3) — hiperparametre, model seçimi ve early stopping için
  - **Test:** `10.000` görüntü (sınıf başına `100` — %16,7) — orijinal test kümesine tüm deneyler bitene kadar dokunulmaz
- **Ön İşleme ve Augmentation Kuralı:**
  - Eğitim verisi: `RandomCrop(32, padding=4)` → `RandomHorizontalFlip()` → `Resize(64×64)` → `ToTensor()` → ImageNet `Normalize`.
  - Validation ve Test verisi: **Rastgele augmentation yok** — yalnızca `Resize(64×64)` → `ToTensor()` → ImageNet `Normalize`.
  - `64×64` büyütme, ara katmanlarda kullanılabilir uzamsal feature map boyutları (`stage2: 8×8`, `stage3: 4×4`) elde etmek içindir.
  - **Kritik kural:** Teacher ve Student aynı batch içinde birebir aynı augment edilmiş görüntüyü görür.

---

## 3. Şu Ana Kadar Adım Adım Neler Yaptık ve Nasıl Yaptık? (Bölüm C — Faz 3)

Bu bölüm, **şu ana kadar gerçekten tamamlanan** işlerin eksiksiz kaydıdır.

### Adım 1 — GitHub Deposunun Oluşturulması ve Masaüstüne Bağlanması
- GitHub'da `DL-Dynamic-Hybrid-Knowledge-Distillation` deposu açıldı (`Initial commit: 699284c`, `master` dalı).
- Depo yerel olarak Masaüstüne klonlandı (`~/Desktop/DL-Dynamic-Hybrid-Knowledge-Distillation`) ve görsel Git takibi için **SourceTree**'ye eklendi.
- Faz 3 tamamlandığında tüm temel dosyalar temiz bir commit (`e23d8dc — Phase 3: Initialize project structure, configs, and MPS environment`) ile `origin/master` dalına pushlandı.

### Adım 2 — İzole Python 3.12 Sanal Ortamı (`.venv`) ve Kütüphane Kurulumu (Faz 3.1 – 3.2)
- macOS'in eski sistem Python'ı (`3.9.6`) yerine Apple Silicon'da yerel (`arm64`) çalışan **Homebrew Python 3.12.15** kullanılarak proje içinde izole `.venv` oluşturuldu:
  ```bash
  /opt/homebrew/bin/python3.12 -m venv .venv
  source .venv/bin/activate
  python -m pip install torch torchvision numpy pandas scikit-learn \
      matplotlib seaborn tensorboard tqdm pillow pyyaml pytest
  pip freeze > requirements.txt
  ```
- Kurulan ana kütüphaneler ve projedeki görevleri:

| Kütüphane | Kurulu Sürüm | Projedeki Görevi |
| :--- | :---: | :--- |
| `torch` | `2.16.0` | Derin öğrenme çerçevesi ve Apple MPS GPU hızlandırması |
| `torchvision` | `0.29.2` | `ResNet34`, `MobileNetV2`, `CIFAR100` ve görüntü dönüşümleri |
| `numpy` | `2.5.5` | Sayısal diziler ve indeks işlemleri |
| `scikit-learn` | `1.10.0` | Stratified Train/Validation bölme ve sınıflandırma metrikleri |
| `pandas` | `3.1.2` | Epoch geçmişlerinin (`history.csv`) ve sonuç tablolarının kaydı |
| `matplotlib` / `seaborn` | `3.11.2` / `0.13.2` | Eğitim grafikleri, Confusion Matrix ve Grad-CAM görselleri |
| `tensorboard` | `2.22.0` | Eğitim sürecinin canlı takibi |
| `tqdm` / `pillow` | `4.70.2` / `13.0.0` | İlerleme çubuğu ve görüntü işleme altyapısı |
| `PyYAML` | `6.0.5` | `configs/*.yaml` deney ayar dosyalarını okuma |
| `pytest` | `9.2.0` | Veri bölme, boyut, loss ve dondurulmuş Teacher testleri |

- Tüm bağımlılıkların tam sürümleri `requirements.txt` dosyasına (43 paket) sabitlendi.

### Adım 3 — Donanım Tespiti ve Apple Silicon MPS GPU Doğrulaması (Faz 3.3)
- Makine donanımı doğrulandı: **Apple M2**, **16 GB unified memory** (rehber 8 GB RAM'e göre güvenli planlandığı için başlangıç ayarlarımız olan `batch_size=32`, `num_workers=0`, `pin_memory=False` ekstra bellek rahatlığıyla çalışacaktır).
- Tekrarlanabilirlik ve cihaz yönetimi için `src/utils.py` yazıldı (`set_seed`, `get_device`, `get_mps_memory_mb`, `check_environment`).
- `python -m src.utils` çalıştırılarak M2 GPU üzerinde gerçek bir tensör çarpımı doğrulandı:

```text
Python:        3.12.15 (arm64)
PyTorch:       2.16.0
MPS built:     True
MPS available: True
Device:        mps
Tensor test:   shape=(3, 3), sum(x @ x.T)=6.8799
MPS allocated: 0.0002 MB
```

### Adım 4 — Modüler Klasör Mimarisi ve Deney Konfigürasyonları (Faz 3.4)
- Teacher, Student, Feature Adapter, Loss fonksiyonları ve eğitim döngüsünün birbirinden bağımsız geliştirilebilmesi için modüler paket iskeleti kuruldu (`src/`, `src/models/`, `src/losses/`, `configs/`, `tests/`).
- Büyük dosyaların (`.venv/`, indirilecek CIFAR-100 verisi, `.pth` checkpoint ağırlıkları, geçici deney logları) Git deposunu şişirmemesi için `.gitignore` yapılandırıldı; boş çıktı klasörlerinin GitHub'da korunması için `.gitkeep` dosyaları eklendi.
- `E0`–`E6` deneylerinin tüm başlangıç hiperparametreleri `configs/` altında 7 ayrı YAML dosyası olarak tanımlandı.

---

## 4. Dosya ve Klasör Rehberi (Hangi Dosya Ne İşe Yarıyor?)

### 4.1. Mevcut Klasör Yapısı

```text
DL-Dynamic-Hybrid-Knowledge-Distillation/
├── .gitignore                  # Git'in yok sayacağı büyük/yerel dosya kuralları
├── .venv/                      # [Sadece yerelde] Python 3.12 + PyTorch sanal ortamı
├── README.md                   # Şu an okuduğun proje rehberi ve ilerleme günlüğü
├── requirements.txt            # Sabitlenmiş 43 Python paketi listesi
│
├── configs/                    # E0–E6 deney ayarları (hiperparametreler)
│   ├── teacher.yaml            #   E0 — ResNet34 Teacher (backbone_lr=1e-4, fc_lr=1e-3)
│   ├── baseline.yaml           #   E1 — MobileNetV2 Baseline (sadece Cross-Entropy)
│   ├── response.yaml           #   E2 — Response KD (T=4.0, lambda=1.0)
│   ├── feature.yaml            #   E3 — Feature KD (stage2 & stage3, lambda=1.0)
│   ├── attention.yaml          #   E4 — Attention KD (stage2 & stage3, lambda=1.0)
│   ├── hybrid_fixed.yaml       #   E5 — Sabit Hibrit KD (wR=wF=wA=1/3)
│   └── hybrid_dynamic.yaml     #   E6 — Dinamik Hibrit KD (wR aralığı: 0.2 – 0.8)
│
├── src/                        # Ana kaynak kod paketi
│   ├── __init__.py             #   src klasörünü Python paketi yapar
│   ├── utils.py                #   Seed sabitleme, MPS cihaz seçimi, bellek ve GPU testi
│   ├── models/
│   │   └── __init__.py         #   [Faz 5–6 & 10'da dolacak] teacher.py, student.py, adapters.py
│   └── losses/
│       └── __init__.py         #   [Faz 9–14'te dolacak] response, feature, attention, hybrid loss
│
├── data/
│   └── .gitkeep                #   [Faz 4'te CIFAR-100 buraya inecek — Git dışında tutulur]
├── checkpoints/
│   └── .gitkeep                #   [Faz 7+'da .pth model ağırlıkları buraya kaydedilir — Git dışında]
├── experiments/
│   └── .gitkeep                #   [Faz 7+'da her deneyin history.csv & config.json çıktıları — Git dışında]
├── results/
│   └── .gitkeep                #   [Faz 21–22'de final tabloları ve Grad-CAM görselleri]
└── tests/
    └── __init__.py             #   [Faz 4+'da pytest doğrulama testleri buraya eklenecek]
```

### 4.2. Dosyaların Tek Tek Görevleri

| Dosya / Klasör | GitHub'a Gider mi? | Ne İşe Yarar? |
| :--- | :---: | :--- |
| **`README.md`** | Evet | Projenin amacını, teorisini, deney planını, dosya rehberini ve faz bazlı ilerleme günlüğünü tutar. |
| **`.gitignore`** | Evet | `.venv/`, indirilen veri seti (`data/`), ağır model ağırlıkları (`*.pth`) ve geçici logların GitHub'a yanlışlıkla yüklenmesini engeller. |
| **`requirements.txt`** | Evet | `pip freeze` çıktısıdır; başka bir bilgisayarda `pip install -r requirements.txt` ile aynı ortamın kurulmasını sağlar. |
| **`.venv/`** | Hayır | Projeye özel Python 3.12 ve PyTorch kurulumudur. Yüzlerce MB olduğu için yalnızca kendi bilgisayarında durur. |
| **`configs/*.yaml`** | Evet | Her deneyin (`E0`–`E6`) `batch_size`, `epochs`, `lr`, `temperature`, `lambda_kd` ve ağırlık ayarlarını koddan ayrı, okunabilir biçimde saklar. |
| **`src/utils.py`** | Evet | 4 yardımcı fonksiyon içerir: `set_seed()` (Python/NumPy/PyTorch/MPS seed sabitleme), `get_device()` (`mps` veya `cpu` seçimi), `get_mps_memory_mb()` (MPS bellek ölçümü) ve `check_environment()` (GPU doğrulama testi). |
| **`src/__init__.py`, `src/models/__init__.py`, `src/losses/__init__.py`, `tests/__init__.py`** | Evet | Python'un bu klasörleri içe aktarılabilir modül/paket (`from src.utils import ...`) olarak tanımasını sağlar. |
| **`data/.gitkeep`** | Evet (sadece `.gitkeep`) | Git boş klasörleri saklamaz. `.gitkeep` sayesinde klasör yapısı GitHub'da görünür, içine inen CIFAR-100 dosyaları ise `.gitignore` ile dışarıda bırakılır. |
| **`checkpoints/.gitkeep`** | Evet (sadece `.gitkeep`) | Eğitilen `teacher_best.pth` ve Student ağırlıklarının yerel saklama klasörüdür. |
| **`experiments/.gitkeep`** | Evet (sadece `.gitkeep`) | Her deney koşusunun epoch bazlı `history.csv` ve `config.json` loglarının tutulacağı klasördür. |
| **`results/.gitkeep`** | Evet (sadece `.gitkeep`) | Nihai karşılaştırma tablolarının, grafiklerin ve Grad-CAM çıktılarının toplanacağı klasördür. |

### 4.3. Konfigürasyon Dosyaları Özeti (`configs/`)

| Dosya | Deney | Model | LR | Epoch | Batch | KD Parametreleri |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `teacher.yaml` | E0 | `ResNet34` (pretrained) | Backbone `1e-4` / FC `1e-3` | 30 | 32 | Yok (Early Stopping: 7) |
| `baseline.yaml` | E1 | `MobileNetV2` | `1e-3` | 30 | 32 | Yok (yalnızca Cross-Entropy) |
| `response.yaml` | E2 | `MobileNetV2` | `1e-3` | 30 | 32 | $T=4.0$, $\lambda=1.0$ |
| `feature.yaml` | E3 | `MobileNetV2` | `1e-3` | 30 | 32 | `stage2`, `stage3`, $\lambda=1.0$ |
| `attention.yaml` | E4 | `MobileNetV2` | `1e-3` | 30 | 32 | `stage2`, `stage3`, $\lambda=1.0$ |
| `hybrid_fixed.yaml` | E5 | `MobileNetV2` | `1e-3` | 30 | 32 | $T=4.0$, $\lambda=1.0$, $w_R=w_F=w_A=1/3$ |
| `hybrid_dynamic.yaml` | E6 | `MobileNetV2` | `1e-3` | 30 | 32 | $T=4.0$, $\lambda=1.0$, $w_R \in [0.2, 0.8]$ |

---

## 5. Şu An Çalıştırabileceğin Doğrulama Komutları

Şu an repo **Faz 3** seviyesindedir; ortamın ve M2 GPU'nun sağlıklı çalıştığını istediğin zaman şu iki komutla doğrulayabilirsin:

```bash
# 1) Proje sanal ortamını aktif et
source .venv/bin/activate

# 2) PyTorch ve Apple MPS GPU kontrolünü çalıştır
python -m src.utils
```

---

## 6. Proje İlerleme Takibi (Master Checklist)

**Güncel İlerleme:** `1 / 25` (Bölüm C — Faz 3 tamamlandı; sıradaki adım: **Faz 4 — CIFAR-100 Veri Altyapısı**)

### Altyapı (Bölüm C — Faz 3 & Faz 4)
- [x] **Python ortamı ve MPS kurulumu** *(Faz 3 — Python 3.12, PyTorch 2.16.0, `Device: mps`, klasör mimarisi ve `configs/`)*
- [ ] **CIFAR-100 indirme** *(Sıradaki adım: Faz 4)*
- [ ] **Stratified Split (45.000 / 5.000 / 10.000)** *(Sıradaki adım: Faz 4)*
- [ ] **Preprocessing ve DataLoader doğrulaması** *(Sıradaki adım: Faz 4)*

### Modeller (Bölüm D & E — Faz 5 – 8)
- [ ] ResNet34 Teacher implementasyonu (`src/models/teacher.py`)
- [ ] Teacher eğitimi ve checkpoint (`checkpoints/teacher_best.pth`)
- [ ] MobileNetV2 Student implementasyonu (`src/models/student.py`)
- [ ] Baseline Student eğitimi (`E1`)

### Knowledge Distillation (Bölüm F & G — Faz 9 – 13)
- [ ] Response-Based Loss (`src/losses/response_loss.py`)
- [ ] Feature Adapter (`src/models/adapters.py`)
- [ ] Feature-Based Loss (`src/losses/feature_loss.py`)
- [ ] Attention-Based Loss (`src/losses/attention_loss.py`)
- [ ] Fixed Hybrid Loss (`E5`)
- [ ] Entropy-Based Dynamic Weighting (Shannon Entropy)
- [ ] Dynamic Hybrid Loss (`E6`)

### Deneysel Çalışmalar (Bölüm H & I — Faz 14 – 18)
- [ ] Smoke Test & Birim Testleri
- [ ] Hyperparameter Optimization
- [ ] Ablation Study
- [ ] Çoklu Seed Eğitimleri (`42`, `123`, `456`)
- [ ] Test Evaluator (`src/evaluator.py`)

### Analiz ve Açıklanabilirlik (Bölüm J & K — Faz 19 – 22)
- [ ] Accuracy, Macro Precision, Macro Recall ve Macro F1
- [ ] Top-5 Accuracy
- [ ] Parametre Sayısı, Compression Ratio ve Inference Time Analizi
- [ ] Grad-CAM Karşılaştırması (`src/explainability.py`)
- [ ] Nihai Sonuçların Saklanması ve KRR Analizi
