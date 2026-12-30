# DL-Dynamic-Hybrid-Knowledge-Distillation

## Makale ve sunum

- [IEEE konferans makalesi (PDF)](paper/CIFAR-100_Makale.pdf)
- [Proje sunumu (PDF)](paper/CIFAR-100_Sunum.pdf)

## Proje neyi araştırıyor?

Bir görüntü sınıflandırma modelini küçültürken doğruluğunu ne kadar koruyabiliriz? Bu projede büyük model olarak **ResNet34 (Teacher)**, daha küçük model olarak **MobileNetV2 (Student)** seçildi. Her iki model için görüntü sınıflandırma problemi **CIFAR-100** üzerinde tanımlandı.

Knowledge Distillation, küçük modelin veri etiketlerine ek olarak büyük modelin ürettiği çıktılardan öğrenmesi fikridir. Örneğin etiket görüntünün hangi sınıfa ait olduğunu söyler. Teacher'ın 100 sınıfa verdiği ham puanlar, modelin o görüntüyü başka hangi sınıflara yakın bulduğunu da gösterir. Ara katman çıktıları ise Teacher'ın görüntüyü içeride nasıl temsil ettiği hakkında farklı bir bilgi kaynağı sağlar.

Araştırma sorusu, Teacher'ın tahmin belirsizliğine göre her görüntü için bu bilgi kaynaklarına farklı ağırlık vermenin Student'ın sınıflandırma başarısını artırıp artırmayacağıdır.

## Depoda şu anda ne çalışıyor?

ResNet34 Teacher’dan MobileNetV2 Student’a bilgi aktarımı incelendi. **Bir Baseline ve beş bilgi aktarımı yöntemi** aynı Student mimarisiyle karşılaştırıldı. Student, Teacher’dan **%88,98 daha az parametreye** sahip. Apple M2’de 18 hiperparametre denemesi, 6 ablation deneyi ve ana model koşuları dahil toplam 43 eğitim tamamlandı. 25 checkpoint hem resmî CIFAR-100 hem ciFAIR-100 test bölümünde değerlendirildi.

Üç seed ortalamasında **Feature KD**, Baseline’ı resmî testte **2,49 yüzde puan** (`%58,66`), ciFAIR-100’de **2,55 yüzde puan** (`%55,43`) geçti. Fixed Hybrid, her iki testte de Dynamic Hybrid’in yaklaşık **0,12–0,13 puan** önündeydi. [ciFAIR-100 karşılaştırması](#cifair-100-ek-test-değerlendirmesi)

| İncelemek istediğin bölüm | Dosya |
| --- | --- |
| Görüntüler nereden geliyor ve modele ne biçimde veriliyor? | [src/dataset.py](src/dataset.py) |
| Teacher ve Student nasıl kuruluyor, ne döndürüyor? | [Teacher](src/models/teacher.py), [Student](src/models/student.py) |
| Apple GPU veya CPU nasıl seçiliyor? | [src/utils.py](src/utils.py) |
| Teacher nasıl eğitiliyor ve en iyi ağırlıklar nasıl yükleniyor? | [src/train_teacher.py](src/train_teacher.py), [configs/teacher.yaml](configs/teacher.yaml) |
| Bilgi aktarımı kayıpları ve kanal adaptörleri nerede? | [Response](src/losses/response_loss.py), [Feature](src/losses/feature_loss.py), [Attention](src/losses/attention_loss.py), [Hybrid](src/losses/hybrid_loss.py), [Feature Adapters](src/models/adapters.py) |
| Yedi yöntem tek eğitim, HPO, ablation ve çoklu seed hattına nasıl bağlanıyor? | [Loss dispatcher](src/losses/__init__.py), [Ortak trainer](src/trainer.py), [Experiment runner](train.py), [HPO](hpo.py), [Ablation](ablation.py), [Multi-seed](multiseed.py) |
| Test kümesi değerlendirmesi ve sınıflandırma metrikleri nerede? | [Test evaluator](src/evaluator.py), [Test CLI](evaluate.py), [Test sonuçları](results/test_metrics_per_run.csv) |
| Model verimliliği, sıkıştırma oranı ve çıkarım hızı nerede? | [Verimlilik modülü](src/metrics.py), [Verimlilik tablosu](results/efficiency_metrics.csv) |
| Nihai 3-seed özet tablosu, KRR ve grafikler nerede? | [Raporlama modülü](src/reporting.py), [Nihai özet CSV](results/final_results_summary.csv), [Grafikler](results/figures) |
| Grad-CAM açıklanabilirlik ve Teacher–Student odak analizi nerede? | [Grad-CAM modülü](src/explainability.py), [Vaka tablosu](results/gradcam_cases.csv), [Hizalama özeti](results/gradcam_alignment_summary.csv) |
| Donanım bellek/süre profili ve eğitim toplamları nerede? | [Donanım raporu](src/hardware_report.py), [Donanım özeti JSON](results/hardware_summary.json) |
| Eğitilmiş modellerle tarayıcıda canlı görüntü testi nasıl açılır? | [Canlı web demosu](demo.py) (`http://127.0.0.1:8000`) |

## Faz 0–2 · Araştırma ve deney tasarımı

- **Karşılaştırmanın referansı belirlendi.** Yalnızca gerçek etiketlerle öğrenen bir MobileNetV2, Student için başlangıç çizgisi (baseline) olarak tanımlandı. Karşılaştırmalarda Student mimarisi aynı tutularak öğrenme yönteminin etkisinin ölçülmesi esas alındı.
- **Bilgi kaynakları seçildi.** Teacher'ın sınıf skorları Response KD, ara katman özellikleri Feature KD, görüntünün hangi bölgelerinde güçlü aktivasyon oluştuğunu gösteren haritalar ise Attention KD için bilgi kaynağı olarak belirlendi. Sabit ağırlıklı hibrit yöntem, dinamik ağırlıklandırmanın etkisini ölçmek için karşılaştırma grubu olarak seçildi.
- **Veri bölümlerinin görevleri belirlendi.** Eğitim verisi ağırlıkların öğrenilmesine, doğrulama verisi model ve ayar seçimine, orijinal test verisi nihai değerlendirmeye ayrıldı. Sınıf dağılımının bölme sırasında korunması kararlaştırıldı.

## Faz 3 · Geliştirme ortamı ve deney ayarları

1. Apple Silicon üzerinde Python 3.12 için ayrı bir `.venv` ortamı oluşturuldu. Projenin paketlerini sistem Python'ından ayırmak ve aynı sürümlerle çalışabilmek için kullanılan sürümler [requirements.txt](requirements.txt) dosyasına kaydedildi.
2. Tekrar kullanılan cihaz seçimi, rastgelelik ayarı ve MPS bellek kontrolü [src/utils.py](src/utils.py) dosyasına alındı. MPS kullanılabiliyorsa Apple GPU, aksi durumda CPU seçiliyor. Apple M2 üzerinde Python 3.12.15 (`arm64`) ve PyTorch 2.16.0 ile 3×3 tensör çarpımı MPS üzerinde tamamlandı. Paket sürümleri ve bağımlılık uyumu da doğrulandı.
3. Model, kayıp ve test kodu için `src/models/`, `src/losses/` ve `tests/` ayrıldı. Veri, model ağırlıkları ve deney çıktıları için proje klasörleri oluşturuldu. Yerelde bulunan büyük dosyaların Git'e eklenmesini önleyen kurallar [.gitignore](.gitignore) dosyasına yazıldı.

### Deney dosyaları

Deneylerin ayarları Python kodundan bağımsız düzenlenebilmesi için yedi YAML dosyasına yazıldı. Bu dosyalara 64×64 görüntü boyutu, yüzde 10 doğrulama oranı, 32 görüntülük batch, `42` başlangıç seed'i ve 30 epoch gibi başlangıç değerleri kaydedildi.

| Deney | Kaydedilen karşılaştırma | Ayar dosyası |
| --- | --- | --- |
| E0 | ResNet34 Teacher | [teacher.yaml](configs/teacher.yaml) |
| E1 | MobileNetV2 baseline | [baseline.yaml](configs/baseline.yaml) |
| E2 | Sınıf skorlarıyla bilgi aktarımı | [response.yaml](configs/response.yaml) |
| E3 | Ara katman özellikleriyle bilgi aktarımı | [feature.yaml](configs/feature.yaml) |
| E4 | Dikkat haritalarıyla bilgi aktarımı | [attention.yaml](configs/attention.yaml) |
| E5 | Sabit ağırlıklı hibrit yöntem | [hybrid_fixed.yaml](configs/hybrid_fixed.yaml) |
| E6 | Entropiye dayalı dinamik hibrit yöntem | [hybrid_dynamic.yaml](configs/hybrid_dynamic.yaml) |

## Faz 4 · CIFAR-100 görüntüleri nasıl hazırlanıyor?

1. **Veri indirildi.** Torchvision, CIFAR-100 arşivini `data/` altına indirdi ve açtı. Yükleyici bir sonraki çalıştırmada bu yerel kopyayı kullanıyor. [CIFAR-100 veri kümesi](https://cave.cs.toronto.edu/kriz/cifar.html)
2. **Eğitim ve doğrulama bölündü.** Orijinal 50.000 eğitim örneğinin yüzde 90'ı eğitime, yüzde 10'u doğrulamaya ayrıldı. Bölme her sınıfın oranını koruyor ve `split_seed=42` ile tekrarlanabiliyor. CIFAR-100'ün orijinal test bölümü ayrı tutuldu.
3. **Görüntü dönüşümleri eklendi.** Eğitim görüntülerine çeşitlilik katmak için dolgulu rastgele kırpma ve rastgele yatay çevirme uygulandı. Doğrulama ve testte aynı görüntüyü tekrar okuduğumuzda aynı sonucu alabilmek için bu işlemler yalnızca eğitimde kullanılıyor. Üç bölümde de görüntüler 64×64 boyutuna getiriliyor, tensöre çevriliyor ve Teacher'ın ImageNet başlangıç ağırlıklarıyla uyumlu biçimde normalize ediliyor.
4. **Üç DataLoader oluşturuldu.** `make_loaders()` sırasıyla eğitim, doğrulama ve test yükleyicilerini döndürüyor. DataLoader, örnekleri tek tek vermek yerine varsayılan olarak 32 görüntü ve 32 etiketten oluşan bir grup (batch) veriyor. Eğitim sırası ayrı bir seed ile karıştırılıyor. Doğrulama ve test sıralı okunuyor. Rehberdeki başlangıç bellek ayarları gereği ek veri yükleme süreçleri açılmıyor (`num_workers=0`) ve `pin_memory=False` kullanılıyor. [Veri yükleyicisi](src/dataset.py)

### Gerçek veriyle kontrol edilenler

Eğitim ve doğrulama indekslerinin ayrık olduğu ve birlikte orijinal 50.000 eğitim örneğini kapsadığı doğrulandı. Üç bölüm de 100 sınıf içeriyor.

| Veri bölümü | Toplam görüntü | Sınıf başına |
| --- | ---: | ---: |
| Eğitim | 45.000 | 450 |
| Doğrulama | 5.000 | 50 |
| Test | 10.000 | 100 |

Her bölümün ilk batch'inde görüntüler `(32, 3, 64, 64)` biçiminde `float32` tensörlerdi. Bu sırasıyla 32 görüntü, 3 renk kanalı, 64 piksel yükseklik ve 64 piksel genişlik demek. Etiketler ise her görüntü için bir sınıf numarası içeren `(32,)` biçiminde `int64` bir tensördü.

Eğitim seed'i `42` yerine `123` olduğunda görüntülerin sırası değişti ve bölümlere üyelik aynı kaldı. Doğrulama ve test batch'leri yeniden okunduğunda aynı çıktılar alındı. [Veri testleri](tests/test_dataset.py)

Ham 32×32 RGB pikselleri karşılaştırıldığında resmî test bölümündeki 8 görüntünün eğitimde, 2 görüntünün doğrulamada aynen yer aldığı görüldü. Eğitim ve doğrulama arasında da pikselleri birebir eşleşen iki görüntü bulundu. Yöntem sıralamasının değişip değişmediğini görmek için mevcut checkpoint’ler ciFAIR-100 üzerinde de değerlendirildi. [ciFAIR veri yayını](https://cvjena.github.io/cifair/)

## Faz 5 · ResNet34 Teacher bir görüntüden ne çıkarıyor?

1. **ResNet34 gövdesi kuruldu.** Görüntüleri işleyen katmanlar, daha önce görüntü temsilleri öğrenmiş bir başlangıç noktası sağlamak için Torchvision'ın ImageNet ağırlıklarıyla (`IMAGENET1K_V1`) başlatıldı. Gövde ağırlıklarının arşivle eşleştiği kontrol edildi.
2. **Sınıflandırma katmanı değiştirildi.** Orijinal son katmanın yerine CIFAR-100 için 100 çıkışlı bir `fc` katmanı eklendi. Her çıkış, bir sınıfın ham skoru (logit). Bu skorlar modelin son katmanından doğrudan gelir.
3. **İki ara katman çıkışı alındı.** İleri geçişte `layer2` çıktısı `stage2`, `layer3` çıktısı `stage3` olarak saklanıyor. Böylece aynı görüntü için biri daha ayrıntılı bir 8×8 ızgarada, diğeri daha küçük bir 4×4 ızgarada iki özellik haritası elde ediliyor. Bu haritalar sınıf skorlarının yanında modelin görüntüden çıkardığı ara temsilleri de erişilebilir kılıyor. [Teacher modeli](src/models/teacher.py)

### MPS üzerinde alınan çıktılar

Teacher, kaydedilen E0 ayarlarıyla 32 gerçek CIFAR-100 doğrulama görüntüsünü Apple MPS üzerinde tek bir ileri geçişte işledi. **21.335.972 parametre** sayıldı ve aşağıdaki boyutlar ölçüldü.

| Çıktı | Ölçülen boyut | Okunuşu |
| --- | --- | --- |
| Sınıf skorları | `(32, 100)` | 32 görüntünün her biri için 100 skor |
| `stage2` | `(32, 128, 8, 8)` | Görüntü başına 128 kanallı, 8×8 özellik haritası |
| `stage3` | `(32, 256, 4, 4)` | Görüntü başına 256 kanallı, 4×4 özellik haritası |

Teacher testi, ağırlık indirmeden bu çıktı biçimini ve Teacher'ın logitlerinin aynı ResNet34 gövdesinin standart ileri geçişiyle eşleştiğini kontrol ediyor. Faz 5 doğrulamasında veri testleriyle birlikte üç otomatik test geçti. [Teacher testi](tests/test_teacher.py)

## Faz 6 · MobileNetV2 Student

1. **Daha küçük model kuruldu.** MobileNetV2, görüntüyü önce kanal başına ayrı ayrı işler, ardından kanalları 1×1 filtrelerle birleştirir. Bu yapı, Student için daha az parametreli bir mimari seçmemizin nedenlerinden biri. Model `weights=None` ile rastgele başlatıldı. Böylece deney tasarımında Student yöntemleri için aynı başlangıç koşulunu kullanabiliyoruz. Son sınıflandırma katmanı CIFAR-100 için 100 çıkış verecek şekilde değiştirildi. [Student modeli](src/models/student.py)
2. **Teacher ile karşılaştırılabilir ara çıktılar alındı.** MobileNetV2'nin sıfırdan başlayan blok indekslerinden `6` ve `13`, sırasıyla `stage2` ve `stage3` olarak döndürülüyor. Bu bloklar, Teacher'ın aynı adlı çıktılarıyla yükseklik ve genişlik bakımından eşleşiyor. Kanal sayıları ise her mimarinin ürettiği özellik sayısına göre farklı.

### İki model aynı görüntüleri işlediğinde

İki model önce 2 örneklik sentetik bir batch ile CPU'da, ardından aynı 32 gerçek CIFAR-100 doğrulama görüntüsüyle MPS üzerinde çalıştırıldı. Aşağıdaki boyutlar MPS çalıştırmasında ölçüldü. Özellik haritalarındaki dört sayı sırasıyla **batch, kanal, yükseklik ve genişliği** gösteriyor.

| Çıktı | ResNet34 Teacher | MobileNetV2 Student |
| --- | --- | --- |
| Sınıf skorları | `(32, 100)` | `(32, 100)` |
| `stage2` | `(32, 128, 8, 8)` | `(32, 32, 8, 8)` |
| `stage3` | `(32, 256, 4, 4)` | `(32, 96, 4, 4)` |

Parametre sayımı Student için **2.351.972**, Teacher için **21.335.972** çıktı. Student yaklaşık **%89 daha az parametreye** sahip. Bu karşılaştırma model boyutunu ölçüyor.

Student testi, logitlerin standart MobileNetV2 ileri geçişiyle eşleştiğini ve iki özellik haritasının doğru bloklardan alındığını kontrol ediyor. **Dört otomatik test geçti.** [Student testi](tests/test_student.py)

## Faz 7 · ResNet34 Teacher eğitimi

1. **CIFAR-100'e ince ayar uygulandı.** ResNet34, ImageNet ağırlıklarıyla başlatıldı ve CIFAR-100 için oluşturulan 100 çıkışlı son katmanla birlikte bütün model eğitime açıldı. Sınıf tahminlerinin hatası, ham skorları (logitleri) gerçek etiketlerle karşılaştıran Cross-Entropy kaybıyla hesaplandı. [Eğitim modülü](src/train_teacher.py)
2. **İki öğrenme oranı kullanıldı.** AdamW ile önceden öğrenmiş gövdeye `0.0001`, yeni sınıflandırma katmanına `0.001` başlangıç oranı verildi. Gövde böylece küçük adımlarla uyarlanırken yeni katman daha hızlı güncellenebiliyor. CosineAnnealingLR iki oranı da epoch sonunda düşürüyor. Ağırlık azaltma katsayısı `0.0001`, batch boyutu `32`, seed `42` ve eğitim üst sınırı `30` epoch olarak ayarlandı. [E0 ayarları](configs/teacher.yaml)
3. **Doğrulama model seçimine bağlandı.** Her epoch sonunda 5.000 doğrulama görüntüsünde kayıp ve top-1 doğruluk ölçülüyor. Top-1, modelin en yüksek skor verdiği sınıfın gerçek etiketle eşleşme oranı. Doğruluk yükseldiğinde ağırlıklar `checkpoints/teacher_best.pth` dosyasına yazılıyor. Art arda 7 epoch boyunca artış olmaması erken durdurma ölçütü olarak kullanılıyor.

Eğitim ve doğrulama ölçümleri yerel `experiments/E0/history.csv` dosyasına epoch başına bir satır olarak yazılıyor. Eğitim komutu depo kökünde çalıştırıldı.

```bash
source .venv/bin/activate
python -m src.train_teacher --config configs/teacher.yaml
```

### E0 eğitim sonucu

Eğitim Apple MPS üzerinde 30 epoch sürdü. Epoch sürelerinin toplamı yaklaşık 50 dakikaydı. Her epoch sonunda aynı 5.000 CIFAR-100 doğrulama görüntüsü kullanıldı.

| Epoch | Eğitim kaybı | Eğitim doğruluğu | Doğrulama kaybı | Doğrulama doğruluğu |
| --- | ---: | ---: | ---: | ---: |
| 1 · İlk ölçüm | 2,0547 | %45,74 | 1,3734 | %61,26 |
| 29 · En iyi doğrulama | 0,0427 | %98,60 | 1,3771 | **%75,92** |
| 30 · Son ölçüm | 0,0383 | %98,81 | 1,3978 | %75,50 |

Checkpoint seçim ölçütü doğrulama doğruluğuydu. En yüksek değeri 29. epoch verdiği için `checkpoints/teacher_best.pth` o epoch’un ağırlıklarını içeriyor. Dosyayı yeniden yükleyip modeli değerlendirme moduna aldığımızda ve parametrelerini dondurduğumuzda MPS üzerinde **5.000 görüntünün 3.796’sı doğru sınıflandırıldı**. Doğrulama doğruluğu **%75,92**, Cross-Entropy kaybı **1,377051** olarak yeniden ölçüldü.

Checkpoint ve epoch bazındaki `experiments/E0/history.csv` dosyası yerelde saklanıyor. Doğrulama testleri, son batch daha küçük olduğunda her örneğin kayba eşit katkı verdiğini ve checkpoint’in yeniden yüklenebilir bir ağırlık dosyası olarak kaydedildiğini kontrol ediyor. **Altı otomatik test geçti.** [Eğitim testleri](tests/test_train_teacher.py)

Yereldeki eğitilmiş Teacher’ı aşağıdaki yardımcıyla açabiliyoruz. Yardımcı, dosyadaki ağırlıkları yükleyip modeli değerlendirme moduna alır ve parametre gradyanlarını kapatır.

```python
from src.train_teacher import load_frozen_teacher
from src.utils import get_device

teacher = load_frozen_teacher("checkpoints/teacher_best.pth", get_device())
```

## Faz 8 · MobileNetV2 baseline eğitimi

1. **Bilgi aktarımı olmadan bir referans kuruldu.** E1, rastgele başlatılan MobileNetV2’nin sınıf skorlarını yalnızca CIFAR-100’ün gerçek etiketleriyle Cross-Entropy üzerinden karşılaştırıyor. Bu koşu, sonraki Student deneylerinde ölçülen bilgi aktarımı etkisini değerlendirmek için baseline’ı oluşturuyor. [Baseline eğitim modülü](src/train_baseline.py)
2. **Veri bölümü ve başlangıç ayarları sabit tutuldu.** Öğrenme oranı `0.001`, ağırlık azaltma katsayısı `0.0001`, batch boyutu `32`, seed `42` ve eğitim süresi `30` epoch olarak ayarlandı. AdamW ve CosineAnnealingLR, Teacher ile paylaşılan denetimli eğitim döngüsüne bağlandı. [E1 ayarları](configs/baseline.yaml), [Ortak eğitim döngüsü](src/trainer.py)
3. **Ölçümler ve ağırlıklar kaydedildi.** Eğitim döngüsü epoch ölçümlerini `experiments/E1/history.csv` dosyasına yazdı. Doğrulama doğruluğu her yükseldiğinde önceki checkpoint, daha iyi sonuç veren ağırlıklarla değiştirildi.

```bash
source .venv/bin/activate
python -m src.train_baseline --config configs/baseline.yaml
```

### E1 eğitim sonucu

MobileNetV2 baseline, Apple MPS üzerinde 30 epoch eğitildi. Epoch sürelerinin toplamı yaklaşık 29 dakikaydı. E0 ile aynı 45.000 eğitim ve 5.000 doğrulama görüntüsü kullanıldı.

| Epoch | Eğitim kaybı | Eğitim doğruluğu | Doğrulama kaybı | Doğrulama doğruluğu |
| --- | ---: | ---: | ---: | ---: |
| 1 · İlk ölçüm | 4,0937 | %6,66 | 3,7460 | %10,62 |
| 29 · En iyi doğrulama | 1,3321 | %60,86 | 1,6683 | **%54,96** |
| 30 · Son ölçüm | 1,3251 | %61,01 | 1,6667 | %54,84 |

En yüksek top-1 doğruluğu 29. epoch verdiği için `checkpoints/student_baseline_seed42.pth` dosyasına o epoch’un ağırlıkları kaydedildi. Checkpoint yeni bir MobileNetV2 modeline yüklenip aynı doğrulama kümesinde MPS ile yeniden ölçüldü. **5.000 görüntünün 2.748’i doğru sınıflandırıldı.** Doğruluk **%54,96**, Cross-Entropy kaybı **1,668298** çıktı ve iki değer de eğitim geçmişiyle eşleşti.

Bu doğruluk, bilgi aktarımı uygulanmadan ölçülen Student referansıdır. Checkpoint ve `experiments/E1/history.csv` yerelde saklanıyor. Altı otomatik test geçti.

## Faz 9 · Response-Based Knowledge Distillation loss

1. **Teacher’ın sınıf skorları yumuşak hedefe çevrildi.** Teacher ve Student aynı görüntüyü gördüğünde ikisinin de logitleri temperature değerine (`T`) bölünüyor. Teacher için softmax, Student için log-softmax hesaplanıyor. `T=4`, Teacher’ın en yüksek skorlu sınıfının yanında diğer sınıflara verdiği göreli puanları da görünür kılıyor.
2. **KL farkı her görüntü için ayrı hesaplandı.** `KL(Teacher || Student)` sınıf ekseninde toplanıyor ve temperature’ın gradyan ölçeğine etkisini dengelemek için `T²` ile çarpılıyor. `response_loss()`, `(batch, sınıf)` şeklindeki iki girdiden `(batch,)` döndürüyor. Ayrı değerlerin korunması, batch ortalaması almayı ve örnek başına ağırlık vermeyi mümkün kılıyor. [Response loss](src/losses/response_loss.py)
3. **Gerçek etiket ve Teacher hedefi birleştirildi.** Student için gerçek etiketlerden Cross-Entropy, Teacher tahminlerinden ise ortalama Response KD loss hesaplanıyor. Toplam loss `Cross-Entropy + lambda_kd × ortalama Response KD`. E2 ayarlarında `T=4` ve `lambda_kd=1`. Teacher logitleri gradyan grafiğinden ayrıldığı için loss’un gradyanı Student’a akıyor. [E2 ayarları](configs/response.yaml)

### Doğrulama

Otomatik testler KL yönünü ve `T²` ölçeğini iki bilinen dağılım üzerinden kontrol etti. Aynı dağılımlarda kaybın yaklaşık sıfır olduğu, farklı dağılımlarda Student’a gradyan aktığı ve Teacher’ın sabit hedef olarak kaldığı doğrulandı. Geçersiz temperature değerleri ve eşleşmeyen girdi boyutları da test edildi. **Toplam 14 test geçti.** [Response loss testleri](tests/test_response_loss.py)

MPS üzerinde dondurulmuş E0 Teacher ve rastgele başlatılan MobileNetV2 Student aynı 32 CIFAR-100 eğitim görüntüsüyle çalıştırıldı. Her iki modelin logit boyutu `(32, 100)`, Response KD loss boyutu `(32,)` oldu. Tek optimizer adımında Student’ın ağırlıkları güncellendi ve Teacher’ın ağırlıkları sabit kaldı. Aşağıdaki değerler bu tek batch’in ileri geçiş kontrolünden alındı.

| Ölçüm | Değer |
| --- | ---: |
| Cross-Entropy | 4,735845 |
| Ortalama Response KD loss | 48,484299 |
| Toplam loss | 53,220142 |

## Faz 10 · Feature-Based Knowledge Distillation

1. **Kanal farkı 1×1 konvolüsyon adaptörleriyle çözüldü.** Teacher ve Student `stage2` (8×8) ile `stage3` (4×4) ara katmanlarında aynı uzamsal boyutu üretse de kanal sayıları farklı (`32 → 128` ve `96 → 256`). `FeatureAdapters`, `bias=False` 1×1 konvolüsyonlarla uzamsal boyutu koruyarak Student kanallarını Teacher kanallarına projekte ediyor (toplam **28.672 parametre**). Adaptörler yalnızca eğitim sırasında Student ile birlikte güncelleniyor; çıkarım (inference) aşamasında kullanılmıyor. [Feature Adapters](src/models/adapters.py)
2. **Ara katman uzaklığı her görüntü için Cosine Similarity ile hesaplandı.** Farklı mimarilerin ürettiği özellik haritalarının mutlak büyüklükleri yerine yönsel benzerliğini ölçmek için her uzamsal konumda kanal ekseninde `1 - cosine_similarity` hesaplanıyor ve uzamsal eksenlerde ortalanıyor. `feature_loss()`, `stage2` ve `stage3` uzaklıklarının ortalamasını alarak `(batch,)` biçiminde görüntü başına kayıp döndürüyor ve istenen aşama alt kümesinin (`stages`) seçilmesine izin veriyor. Teacher özellikleri gradyan grafiğinden ayrıldığı için kayıp yalnızca Student ve adaptörlere geri yayılıyor. [Feature loss](src/losses/feature_loss.py)
3. **Gerçek etiket ve ara katman kaybı birleştirildi.** E3 yapılandırması başlangıçta `lambda_kd=1.0` olarak tanımlandı; Faz 17 HPO sonrasında `lambda_kd=2.0` seçilerek [feature.yaml](configs/feature.yaml) güncellendi ve 3 seed ile tam eğitildi. Toplam kayıp `Cross-Entropy + lambda_kd × ortalama Feature KD`.

### Doğrulama

Otomatik testler adaptör projeksiyon boyutlarını, `bias=False` yapısını ve parametre sayısını (`28.672`), iki aşamalı analitik kosinüs uzaklığını, pozitif ölçek değişmezliğini, tek aşama seçimini, gradyanın yalnızca Student ve adaptörlere akmasını (Teacher gradyanının `None` kalmasını) ve geçersiz yapılandırma/boyut hatalarını kontrol etti. **Toplam 21 test geçti.** [Feature loss testleri](tests/test_feature_loss.py)

MPS üzerinde dondurulmuş E0 Teacher, rastgele başlatılan MobileNetV2 Student ve `FeatureAdapters`, E3 ayarlarıyla aynı 32 CIFAR-100 eğitim görüntüsüyle çalıştırıldı. Projeksiyon sonrası `stage2` `(32, 128, 8, 8)` ve `stage3` `(32, 256, 4, 4)` boyutlarıyla Teacher ile eşleşti; Feature KD kaybı `(32,)` döndürdü. Student ve adaptör parametrelerini birlikte içeren tek AdamW adımında Student (`262` kayan noktalı tensör) ve iki adaptör ağırlık tensörü güncellenirken Teacher ağırlıkları sabit kaldı (`grad=None`, ayrılan MPS belleği `127,63 MB`). Aşağıdaki değerler bu tek batch’in ileri geçiş kontrolünden alındı.

| Ölçüm | Değer |
| --- | ---: |
| Cross-Entropy | 4,735845 |
| Stage 2 ortalama Feature KD loss | 1,005040 |
| Stage 3 ortalama Feature KD loss | 0,994618 |
| Ortalama Feature KD loss | 0,999829 |
| Toplam loss | 5,735674 |

## Faz 11 · Attention-Based Knowledge Distillation

1. **Adaptör gerektirmeyen uzamsal dikkat haritası üretildi.** `attention_map()`, bir özellik haritasının kanal ekseni boyunca karelerinin ortalamasını alarak `(batch, C, H, W)` tensörünü `(batch, H×W)` uzamsal vektörüne indirgiyor ve L2-normalize ediyor. Kanal boyutu ortadan kalktığı için Teacher ve Student haritaları Feature Adapter kullanmadan doğrudan karşılaştırılabiliyor (`stage2` için `64`, `stage3` için `16` uzamsal konum). [Attention loss](src/losses/attention_loss.py)
2. **Uzamsal odak farkı her görüntü için ayrı hesaplandı.** `attention_loss()`, L2-normalize edilmiş Student ve Teacher dikkat haritaları arasındaki kareli Öklid uzaklığını (`||Â_s - Â_t||₂²`) hesaplayıp `stage2` ve `stage3` üzerinden ortalayarak `(batch,)` döndürüyor. Fonksiyon istenen aşama alt kümesinin (`stages`) seçilmesine izin veriyor ve Teacher özelliklerini gradyan grafiğinden ayırıyor (`detach`).
3. **Gerçek etiket ve dikkat aktarımı birleştirildi.** E4 ayarları (`stage2`, `stage3`, `lambda_kd=1.0`) Faz 17 HPO’da doğrulanarak korundu ve 3 seed ile tam eğitildi; toplam kayıp `Cross-Entropy + lambda_kd × ortalama Attention KD`. [E4 ayarları](configs/attention.yaml)

### Doğrulama

Otomatik testler `attention_map()` çıktı boyutlarını, L2 birim normunu, işaret/ölçek ve kanal tekrarı değişmezliğini, farklı kanal sayılarındaki analitik kareli L2 uzaklığını, adaptörsüz özdeş uzamsal dikkatte sıfır kaybı, tek aşama seçimini, gradyanın yalnızca Student’a akmasını ve geçersiz boyut hatalarını kontrol etti. **Toplam 27 test geçti.** [Attention loss testleri](tests/test_attention_loss.py)

MPS üzerinde dondurulmuş E0 Teacher ve rastgele başlatılan MobileNetV2 Student, E4 ayarlarıyla aynı 32 CIFAR-100 eğitim görüntüsüyle (adaptör kullanmadan) çalıştırıldı. Her iki modelde dikkat haritaları `stage2` için `(32, 64)`, `stage3` için `(32, 16)` boyutunda üretildi ve Attention KD kaybı `(32,)` döndürdü. Tek AdamW adımında Student (`262` kayan noktalı tensör) güncellenirken Teacher ağırlıkları sabit kaldı (`grad=None`, ayrılan MPS belleği `122,73 MB`). Aşağıdaki değerler bu tek batch’in ileri geçiş kontrolünden alındı.

| Ölçüm | Değer |
| --- | ---: |
| Cross-Entropy | 4,735845 |
| Stage 2 ortalama Attention KD loss | 0,345338 |
| Stage 3 ortalama Attention KD loss | 0,276790 |
| Ortalama Attention KD loss | 0,311064 |
| Toplam loss | 5,046909 |

## Faz 12 · Fixed Hybrid Knowledge Distillation

1. **Üç bilgi kaynağı sabit ağırlıklarla birleştirildi.** `fixed_hybrid_loss()`, her görüntü için ayrı hesaplanan Cross-Entropy, Response KD, Feature KD ve Attention KD kayıplarını `L_H = L_CE + lambda_kd × (w_R·L_R + w_F·L_F + w_A·L_A)` biçiminde birleştirip batch ortalamasını döndürüyor. Varsayılan ağırlıklar `1/3, 1/3, 1/3`; fonksiyon toplamı `1` olan farklı sabit ağırlık üçlülerini de doğrulayarak destekliyor. [Hybrid loss](src/losses/hybrid_loss.py)
2. **Dinamik yöntem için kontrol kaybı tanımlandı.** E5 ayarları (`T=4.0`, `lambda_kd=1.0`, `stage2` + `stage3`, eşit ağırlıklar) Faz 17 HPO’da doğrulanarak korundu ve 3 seed ile tam eğitildi. Bu kurulum, üç bilgi kaynağını birlikte kullanmanın etkisini dinamik ağırlıklandırmadan ayırmak için kontrol grubu oluşturuyor. [E5 ayarları](configs/hybrid_fixed.yaml)

### Doğrulama

Otomatik testler eşit ve özel sabit ağırlık formülünü, `lambda_kd=0` durumunu, üç KD bileşeni ve adaptörlerden birlikte geri yayılımı (Teacher gradyanlarının `None` kalmasını) ve geçersiz `lambda_kd`, ağırlık toplamı ve boyut hatalarını kontrol etti. **Toplam 38 test geçti.** [Hybrid loss testleri](tests/test_hybrid_loss.py)

MPS üzerinde dondurulmuş E0 Teacher, rastgele başlatılan MobileNetV2 Student ve `FeatureAdapters`, E5 ayarlarıyla aynı 32 CIFAR-100 eğitim görüntüsüyle çalıştırıldı. Dört kayıp vektörü de `(32,)` döndürdü. Tek AdamW adımında Student’ın tüm `158` eğitilebilir parametre tensörü ve iki adaptör ağırlığı güncellenirken Teacher sabit kaldı (`grad=None`, ayrılan MPS belleği `123,12 MB`). Eşit katsayıların farklı kayıp ve gradyan ölçekleri ürettiği de aynı batch üzerinde ölçüldü.

| Bileşen | Ham ortalama | Ağırlıklı katkı (`1/3`) | Student gradyan L2 normu |
| --- | ---: | ---: | ---: |
| Cross-Entropy (`L_CE`) | 4,735845 | 4,735845 | 69,6347 |
| Response KD (`L_R`) | 48,484299 | 16,161430 | 68,6125 |
| Feature KD (`L_F`) | 0,999829 | 0,333276 | 0,3023 |
| Attention KD (`L_A`) | 0,311064 | 0,103688 | 1,6565 |
| Birleşik KD (`w·L`) | — | 16,598396 | — |
| **Toplam loss (`L_H`)** | — | **21,334242** | — |

## Faz 13 · Dynamic Hybrid Knowledge Distillation

1. **Teacher kesinliği normalize Shannon entropisiyle ölçüldü.** `teacher_confidence()`, `teacher_logits.detach()` üzerine normal Softmax (`T=1`) uygulayarak `H_n = H(p_t) / log(C)` ve `c = 1 - H_n` güven skorunu `[0, 1]` aralığında her görüntü için ayrı hesaplıyor. [Hybrid loss](src/losses/hybrid_loss.py)
2. **Görüntü başına adaptif ağırlıklar üretildi.** `dynamic_weights()`, güven skorunu `w_R(c) = response_min + (response_max - response_min)·c` ve `w_F(c) = w_A(c) = (1 - w_R(c)) / 2` ile toplamı `1` olan üç ağırlığa dönüştürüyor. İlk tanılamada kullanılan fonksiyon varsayılanı `[0.2, 0.8]` (`w_R = 0.2 + 0.6c`); fonksiyon farklı `response_min` ve `response_max` sınırlarını da doğrulayarak destekliyor. [E6 ayarları](configs/hybrid_dynamic.yaml)
3. **Örnek bazında ağırlıklı hibrit kayıp kuruldu.** `dynamic_hybrid_loss()`, her görüntü için `L_i = L_CE,i + lambda_kd × (w_R,i·L_R,i + w_F,i·L_F,i + w_A,i·L_A,i)` hesaplayıp batch ortalamasını döndürüyor. Teacher logitleri güven hesabında da gradyan grafiğinden ayrılıyor (`detach`). Faz 17 HPO sonrasında `response_min=0.1, response_max=0.7` seçilerek [hybrid_dynamic.yaml](configs/hybrid_dynamic.yaml) güncellendi ve 3 seed ile tam eğitildi.

### Doğrulama

Otomatik testler normalize Shannon entropisi hesabını, uç tek-sınıflı logitlerde `NaN` üretmeden `c=1` ve tekdüze dağılımda `c=0` elde edilmesini, `w_R + w_F + w_A = 1` ve ağırlık sınırlarını (varsayılan ve özel aralıklarla), iki farklı görüntüye farklı katsayı uygulanmasını, gradyanın yalnızca Student ve adaptörlere akmasını ve geçersiz giriş hatalarını kontrol etti. **Toplam 44 test geçti.** [Hybrid loss testleri](tests/test_hybrid_loss.py)

MPS üzerinde dondurulmuş E0 Teacher, rastgele başlatılan MobileNetV2 Student ve `FeatureAdapters`, E6 ayarlarıyla aynı 32 CIFAR-100 eğitim görüntüsüyle çalıştırıldı. Tüm görüntülerde `w_R + w_F + w_A = 1` sağlandı. Tek AdamW adımında Student’ın tüm `158` eğitilebilir parametre tensörü ve iki adaptör ağırlığı güncellenirken Teacher sabit kaldı (`grad=None`, ayrılan MPS belleği `123,12 MB`).

İlk 32 eğitim görüntüsünde `T=1` güven skoru `0,9878–1,0000` (ortalama `0,9989`) olarak ölçüldü. İlk kullanılan `[0.2, 0.8]` sınırlarıyla `w_R` ortalaması `0,7993`, `w_F = w_A` ortalaması `0,1003` oldu. Ek 640 görüntülük kontrolde ortalama güven eğitimde `0,9945`, doğrulamada `0,9506` çıktı.

| Bileşen | Dinamik ağırlıklı katkı | Student gradyan L2 normu |
| --- | ---: | ---: |
| Cross-Entropy (`L_CE`) | 4,735845 | 69,6347 |
| Response KD (`w_R·L_R`) | 38,766788 | 164,6337 |
| Feature KD (`w_F·L_F`) | 0,100312 | 0,0910 |
| Attention KD (`w_A·L_A`) | 0,031210 | 0,4985 |
| Birleşik dinamik KD | 38,898308 | — |
| **Toplam loss** | **43,634155** | — |

## Faz 14 · Unified Training Pipeline

1. **Yedi deney yöntemi ortak bir enum ve loss dispatcher altında toplandı.** `TrainingMethod` (`teacher`, `baseline`, `response`, `feature`, `attention`, `hybrid_fixed`, `hybrid_dynamic`) her yöntemin dondurulmuş Teacher (`uses_teacher`) ve kanal adaptörü (`uses_adapters`) ihtiyacını açıkça tanımlıyor. `compute_loss()`, seçilen yönteme göre ilgili kaybı tek bir noktadan hesaplıyor; özel aşama seçimi (`stages`), sabit ağırlık üçlüsü (`fixed_weights`) ve dinamik aralık (`response_min`, `response_max`) parametrelerini destekliyor. [Loss dispatcher](src/losses/__init__.py)
2. **Ortak eğitim ve doğrulama döngüsü kuruldu.** `train_one_epoch()`, yedi yöntemin tamamını tek bir eğitim döngüsüyle çalıştırıyor; KD yöntemlerinde Teacher’ı `eval()` modunda ve `torch.no_grad()` içinde çalıştırıp adaptörleri `train()` moduna alıyor, kayıp ve doğruluğu örnek sayısıyla ağırlıklandırarak döndürüyor ve sonlu olmayan (`NaN`/`Inf`) kayıplarda hata veriyor. `validate()`, tüm modelleri bağımsız biçimde `eval()` ve `torch.no_grad()` altında ortak Cross-Entropy kaybı ve top-1 doğrulukla ölçüyor. Mevcut E0/E1 denetimli yardımcıları (`run_epoch`, `save_checkpoint`, `fit_supervised`) korundu. [Ortak trainer](src/trainer.py)

### Doğrulama

Otomatik testler `TrainingMethod` özelliklerini, `compute_loss()`’un yedi yöntem için doğrudan hesaplanan değerlerle eşleşmesini, eksik bağımlılık ve bilinmeyen yöntem hatalarını, `train_one_epoch()`’un tüm yedi yöntemde model ve adaptör ağırlıklarını güncelleyip Teacher’ı `eval()` modunda sabit tutmasını ve `validate()`’in eşit olmayan son batch’lerde örnek ağırlıklı Cross-Entropy hesaplamasını doğruladı. **Toplam 56 test geçti.** [Trainer testleri](tests/test_trainer.py)

Apple MPS üzerinde gerçek CIFAR-100 alt kümeleriyle (64 eğitim + 64 doğrulama görüntüsü, batch boyutu `32`) ve dondurulmuş E0 Teacher ile yedi yöntemin tamamı `train_one_epoch()` + `validate()` üzerinden 1 epoch çalıştırıldı. Her yöntemde eğitilen modelin tüm parametre tensörleri (ResNet34 için `110/110`, MobileNetV2 için `158/158`) ve ilgili yöntemlerde iki adaptör tensörü güncellenirken E0 Teacher ağırlıkları sabit kaldı (`grad=None`).

| Yöntem | Eğitim kaybı (2 batch) | Doğrulama CE (2 batch) | Güncellenen tensörler |
| --- | ---: | ---: | --- |
| `teacher` | 4,9800 | 5,7618 | 110/110 model |
| `baseline` | 4,7753 | 4,6101 | 158/158 model |
| `response` | 56,6539 | 4,6100 | 158/158 model |
| `feature` | 5,7935 | 4,6113 | 158/158 model + 2 adaptör |
| `attention` | 5,0521 | 4,6101 | 158/158 model |
| `hybrid_fixed` | 21,6992 | 4,6115 | 158/158 model + 2 adaptör |
| `hybrid_dynamic` | 44,4188 | 4,6119 | 158/158 model + 2 adaptör |

## Faz 15 · Experiment Runner

1. **Tek CLI arayüzüyle tüm deney yöntemleri birleştirildi.** Kök dizindeki [train.py](train.py), hem doğrudan rehber komutlarını (`--method`, `--run`, `--seed`, `--temperature`, `--lambda-kd`) hem de `configs/*.yaml` dosyalarını (`--config`) destekliyor; CLI bayrakları YAML varsayılanlarını ezebiliyor. Aşama seçimi (`--stages`), sabit ağırlıklar (`--fixed-weights`), dinamik sınırlar (`--response-min`, `--response-max`), erken durdurma (`--patience`) ve alt küme sınırlama (`--max-train-samples`, `--max-val-samples`) destekleniyor.
2. **Ortak başlangıç ve kesintiden devam eklendi.** Student aynı seed’de özdeş ağırlıklarla başlıyor. En iyi doğrulama checkpoint’i `checkpoints/<run>.pth` dosyasına, koşu ayarları ve epoch ölçümleri `experiments/<run>/` dizinine yazılıyor. `--resume`, `last_state.pt` dosyasından model, adaptör, optimizer, scheduler ve eğitim geçmişini geri yüklüyor. Mevcut bir koşunun yanlışlıkla ezilmesi varsayılan olarak engelleniyor.
3. **Koşu sonunda en iyi checkpoint yeniden doğrulanıyor.** Eğitim tamamlandığında `checkpoints/<run>.pth` temiz bir modele yüklenip doğrulama kümesinde yeniden ölçülüyor ve kaydedilen en iyi doğrulama kaybı ile doğruluğunu birebir ürettiği kontrol ediliyor.

### Doğrulama

Otomatik testler YAML + CLI birleştirmesini, doğrudan CLI bayraklarını, `config.json`/`history.csv`/`last_state.pt` çıktıları ile üzerine yazma korumasını, adaptörlü `--resume` devamını (kosünüs LR sürekliliği dahil) ve aynı seed’de `baseline` ile `hybrid_dynamic` Student başlangıç ağırlıklarının özdeşliğini doğruladı. **Toplam 61 test uyarı vermeden geçti.** [Runner testleri](tests/test_train_runner.py)

Apple MPS üzerinde 64 eğitim ve 64 doğrulama görüntüsüyle iki epoch’luk Dynamic Hybrid koşusu hem kesintisiz hem ilk epoch’tan sonra `--resume` ile çalıştırıldı. İlk epoch metrikleri ve ikinci epoch öğrenme oranı eşleşti. İkinci epoch sonunda doğrulama CE değerleri sırasıyla `4,631125` ve `4,633410` oldu. Veri sırası ve görüntü dönüşümlerinin rastgelelik durumu checkpoint dışında kaldığı için devam eden koşunun sayısal eğitim izi değişti.

## Faz 16 · İlk Denemeler ve Smoke Test

1. **Rehberdeki 10 smoke kontrolü otomatik test paketine bağlandı.** İleri geçişin tamamlanması, Teacher ve Student logit boyutlarının `(B, 100)` eşleşmesi, `FeatureAdapters` çıktı boyutları (`stage2` ve `stage3`), özdeş logitlerde Response loss’un sıfıra yaklaşması, sonlu kayıp değerleri, Student ve adaptör parametrelerinin güncellenip Teacher gradyanlarının `None` kalması, Attention loss hesabı, dinamik ağırlıkların toplamının `1` olması, en iyi checkpoint kaydı ve doğrulama döngüsü [tests/test_smoke.py](tests/test_smoke.py) içinde doğrulandı. **Toplam 69 otomatik test uyarı vermeden (`-W error`) geçti.**
2. **Yedi yöntemin tamamı Apple MPS üzerinde 2 epoch gerçek CIFAR-100 smoke koşusuyla doğrulandı.** Dondurulmuş E0 Teacher ve ilgili `configs/*.yaml` dosyalarıyla her yöntem `256` eğitim + `128` doğrulama görüntüsü (`batch_size=32`, `2` epoch) üzerinden geçici bir dizine çalıştırıldı; ek olarak en ağır yöntem olan `hybrid_dynamic` için `batch_size=16` (`128` train / `64` val) koşusu da doğrulandı. Tüm 8 koşuda eğitim kaybı 1. epoch’tan 2. epoch’a düştü, `NaN`/`Inf` oluşmadı ve kaydedilen en iyi checkpoint yeniden yüklenerek doğrulama metriklerini birebir üretti.

| Yöntem | Batch boyutu | Epoch 1 kayıp | Epoch 2 kayıp | En iyi val CE | Epoch 2 süresi |
| --- | ---: | ---: | ---: | ---: | ---: |
| `teacher` (sıfırdan) | 32 | 5,0419 | 4,3836 | 4,6189 | 0,57 s |
| `baseline` | 32 | 4,8977 | 4,4702 | 4,6302 | 0,39 s |
| `response` | 32 | 55,4218 | 52,2123 | 4,6470 | 0,48 s |
| `feature` | 32 | 5,9075 | 5,4626 | 4,6248 | 0,48 s |
| `attention` | 32 | 5,1918 | 4,7400 | 4,6263 | 0,48 s |
| `hybrid_fixed` | 32 | 22,1714 | 20,7686 | 4,6376 | 0,48 s |
| `hybrid_dynamic` | 32 | 45,3490 | 42,6655 | 4,6465 | 0,49 s |
| `hybrid_dynamic` | 16 | 45,5157 | 42,3326 | 4,6060 | 0,33 s |

## Faz 17 · Hiperparametre Optimizasyonu ve 30 Epoch Doğrulama

1. **Beş adımlı sıralı arama aracı kuruldu ve çalıştırıldı.** [hpo.py](hpo.py), rehberdeki kontrollü optimizasyon sırasını tek komutla ve yalnızca doğrulama kümesi (`5.000` görüntü) üzerinde yürüttü (test kümesine hiç dokunulmadı). Tüm 18 deneme (`10` epoch, `seed=42`, `batch_size=32`, Apple MPS) toplam **245,5 dakikada** tamamlandı; her denemenin en iyi checkpoint’i yeniden yüklenerek doğrulandı ve sonuçlar `experiments/hpo/summary.csv` ile `experiments/hpo/best_hyperparams.json` dosyalarına kaydedildi.
2. **Kazanan hiperparametreler YAML yapılandırmalarına işlendi.** Adım 1’de `lr=0.001` (`%41,26`), `lr=0.0003`’ü (`%35,42`) açık farkla geçti (mevcut 30 epoch E1 baseline zaten `lr=0.001` ile eğitilmişti). Response (`T=4.0, λ=1.0`), Attention (`λ=1.0`) ve Fixed Hybrid (`λ=1.0`) mevcut YAML varsayılanlarını korudu. Feature KD için `λ=2.0` (`%43,72`, 18 deneme arasında en yüksek 10 epoch doğruluğu ve en düşük doğrulama CE `2,0812`) seçilerek [feature.yaml](configs/feature.yaml) güncellendi. Dynamic Hybrid için `response_min=0.1, response_max=0.7` (`%41,38`) seçilerek [hybrid_dynamic.yaml](configs/hybrid_dynamic.yaml) güncellendi.
3. **Kazanan adaylar 30 epoch tam eğitimle doğrulandı.** Güncel `configs/*.yaml` dosyalarıyla E2–E6 (`response_seed42`, `feature_seed42`, `attention_seed42`, `hybrid_fixed_seed42`, `hybrid_dynamic_seed42`) Apple MPS üzerinde `seed=42` ile 30’ar epoch (toplam **191,1 dakika**) eğitildi. Beş koşunun tamamında en iyi checkpoint temiz `StudentModel` örneğine yeniden yüklenerek doğrulama kaybı ve top-1 doğruluğu birebir doğrulandı.

### 10 Epoch HPO Doğrulama Sonuçları (`seed=42`, `5.000` doğrulama görüntüsü)

| Adım | Deneme | Yöntem | Ayar | En iyi val CE | En iyi val acc | Süre |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | `step1_baseline_lr1e-3` | `baseline` | `lr=0.001` | 2,1849 | **%41,26** | 12,3 dk |
| 1 | `step1_baseline_lr3e-4` | `baseline` | `lr=0.0003` | 2,5160 | %35,42 | 11,4 dk |
| 2 | `step2_response_T2_l0.5` | `response` | `T=2, λ=0.5` | 2,4294 | %40,58 | 13,9 dk |
| 2 | `step2_response_T4_l1.0` | `response` | `T=4, λ=1.0` | 3,3843 | **%40,72** | 13,4 dk |
| 2 | `step2_response_T6_l0.25` | `response` | `T=6, λ=0.25` | 3,0556 | %39,76 | 14,0 dk |
| 2 | `step2_response_T8_l2.0` | `response` | `T=8, λ=2.0` | 4,5933 | %38,14 | 15,0 dk |
| 3 | `step3_feature_l0.5` | `feature` | `λ=0.5` | 2,1581 | %41,74 | 15,3 dk |
| 3 | `step3_feature_l1.0` | `feature` | `λ=1.0` | 2,1543 | %41,46 | 15,2 dk |
| 3 | `step3_feature_l2.0` | `feature` | `λ=2.0` | 2,0812 | **%43,72** | 14,6 dk |
| 3 | `step3_attention_l0.5` | `attention` | `λ=0.5` | 2,1906 | %41,36 | 14,0 dk |
| 3 | `step3_attention_l1.0` | `attention` | `λ=1.0` | 2,1554 | **%42,92** | 13,0 dk |
| 3 | `step3_attention_l2.0` | `attention` | `λ=2.0` | 2,1232 | %42,24 | 13,0 dk |
| 4 | `step4_hybrid_fixed_l0.25` | `hybrid_fixed` | `T=4, λ=0.25` | 2,4736 | %39,86 | 13,2 dk |
| 4 | `step4_hybrid_fixed_l0.5` | `hybrid_fixed` | `T=4, λ=0.5` | 2,6651 | %40,62 | 13,2 dk |
| 4 | `step4_hybrid_fixed_l1.0` | `hybrid_fixed` | `T=4, λ=1.0` | 2,9355 | **%41,84** | 13,2 dk |
| 5 | `step5_hybrid_dynamic_r0.2_0.8` | `hybrid_dynamic` | `T=4, λ=1.0, r=[0.2,0.8]` | 3,3353 | %40,52 | 13,4 dk |
| 5 | `step5_hybrid_dynamic_r0.1_0.7` | `hybrid_dynamic` | `T=4, λ=1.0, r=[0.1,0.7]` | 3,2781 | **%41,38** | 14,1 dk |
| 5 | `step5_hybrid_dynamic_r0.3_0.9` | `hybrid_dynamic` | `T=4, λ=1.0, r=[0.3,0.9]` | 3,4566 | %40,14 | 13,3 dk |

### 30 Epoch Tam Eğitim Doğrulama Karşılaştırması (`seed=42`, `5.000` doğrulama görüntüsü)

| Deney | Yöntem | Seçilen ayar | En iyi epoch | Eğitim acc | Doğrulama CE | Doğrulama acc | Baseline farkı | Süre |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | `teacher` (ResNet34) | `backbone 1e-4, fc 1e-3` | 29 | %98,60 | 1,3771 | **%75,92** | — | 49,7 dk |
| E1 | `baseline` | `lr=0.001` | 29 | %60,86 | 1,6683 | **%54,96** | — | 29,4 dk |
| E2 | `response` | `T=4.0, λ=1.0` | 28 | %59,94 | 2,7375 | **%56,24** | +1,28 puan | 42,9 dk |
| E3 | `feature` | `λ=2.0` | 29 | %64,12 | **1,5532** | **%58,54** | **+3,58 puan** | 39,9 dk |
| E4 | `attention` | `λ=1.0` | 30 | %62,30 | 1,6210 | **%56,16** | +1,20 puan | 35,6 dk |
| E5 | `hybrid_fixed` | `T=4.0, λ=1.0, w=1/3` | 26 | %59,50 | 2,4351 | **%55,32** | +0,36 puan | 36,2 dk |
| E6 | `hybrid_dynamic` | `T=4.0, λ=1.0, r=[0.1,0.7]` | 30 | %60,66 | 2,6690 | **%55,94** | +0,98 puan | 36,5 dk |

- **Seed 42 doğrulamasında** beş KD yönteminin tamamı Baseline’ı geçti. Feature KD en yüksek doğruluğu (`%58,54`, `+3,58` puan) ve en düşük çapraz entropiyi (`1,5532`) verdi. Dynamic Hybrid (`%55,94`), Fixed Hybrid’in (`%55,32`) `0,62` puan önündeydi.
- Tüm checkpoint’ler (`checkpoints/*_seed42.pth`) ve 30 epoch’luk `experiments/*/history.csv` dosyaları yerelde saklanıyor. **72 otomatik test uyarı vermeden (`-W error`) geçti.** [HPO testleri](tests/test_hpo.py)

## Faz 18 · Ablation Study

1. **Kapsamlı ablation çalışma aracı eklendi.** [ablation.py](ablation.py), Faz 17’de tamamlanan ana E1–E6 bileşen matrisinin yanına üç kontrollü ablation grubu ekledi: ikili KD kombinasyonları (`Response + Feature`, `Response + Attention`, `Feature + Attention`), Feature KD ara katman karşılaştırması (`stage2`, `stage3` vs E3 `stage2 + stage3`) ve E6 Dynamic Hybrid’in eğitim kümesindeki gerçek ortalama ağırlıklarını sabit kullanan kontrol modeli. Tüm 6 yeni deney Apple MPS üzerinde `seed=42` ile 30’ar epoch (toplam **237,3 dakika**) çalıştırıldı ve her checkpoint yeniden yüklenerek doğrulandı; sonuçlar `experiments/ablation/summary.csv` ve `experiments/ablation/teacher_mean_weights.json` dosyalarına kaydedildi.
2. **E0 Teacher’ın tüm eğitim kümesindeki deneysel dinamik ağırlık dağılımı ölçüldü.** Dondurulmuş E0 Teacher’ın 45.000 CIFAR-100 eğitim görüntüsü üzerinde `r=[0.1, 0.7]` ile ürettiği ortalama güven skoru **`0,9954 ± 0,0196`** (`min=0,5991`, `max=1,0000`), buna karşılık gelen ortalama ağırlıklar ise **`w_R=0,6973`, `w_F=0,1514`, `w_A=0,1514`** olarak hesaplandı.

### Genişletilmiş Ablation Doğrulama Sonuçları (`seed=42`, `30` epoch, `5.000` doğrulama görüntüsü)

| Grup | Deney | Yapılandırma | En iyi epoch | Doğrulama CE | Doğrulama acc | Baseline farkı | Süre |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| İkili | `ablation_response_feature_seed42` | `w=(0.5, 0.5, 0.0)`, `T=4, λ=1.0` | 29 | 2,5988 | **%55,60** | +0,64 puan | 41,4 dk |
| İkili | `ablation_response_attention_seed42` | `w=(0.5, 0.0, 0.5)`, `T=4, λ=1.0` | 30 | 2,6150 | **%55,82** | +0,86 puan | 42,7 dk |
| İkili | `ablation_feature_attention_seed42` | `w=(0.0, 0.5, 0.5)`, `λ=1.0` | 30 | 1,6007 | **%56,26** | +1,30 puan | 44,0 dk |
| Aşama | `ablation_feature_stage2_seed42` | Feature KD, yalnızca `stage2`, `λ=2.0` | 30 | 1,5640 | **%57,46** | +2,50 puan | 36,7 dk |
| Aşama | `ablation_feature_stage3_seed42` | Feature KD, yalnızca `stage3`, `λ=2.0` | 30 | **1,5402** | **%57,94** | +2,98 puan | 36,0 dk |
| Aşama *(ref)* | `feature_seed42` (E3) | Feature KD, `stage2 + stage3`, `λ=2.0` | 29 | 1,5532 | **%58,54** | **+3,58 puan** | 39,9 dk |
| Kontrol *(ref)* | `hybrid_fixed_seed42` (E5) | Sabit eşit `w=(0.333, 0.333, 0.333)` | 26 | 2,4351 | **%55,32** | +0,36 puan | 36,2 dk |
| Kontrol *(ref)* | `hybrid_dynamic_seed42` (E6) | Dinamik `r=[0.1, 0.7]` | 30 | 2,6690 | **%55,94** | +0,98 puan | 36,5 dk |
| Ortalama kontrol | `ablation_dynamic_mean_fixed_seed42` | Sabit `w=(0.6973, 0.1514, 0.1514)` | 28 | 2,6346 | **%56,18** | +1,22 puan | 36,5 dk |

- **Katman seçimi.** Seed 42’de iki katmanlı E3 (`%58,54`) doğrulamada her iki tekil katmandan daha yüksek doğruluk verdi. Resmî testte yalnızca `stage2` kullanan koşu `%58,71` ile iki katmanlı E3’ün (`%58,38`) önüne geçti.
- **İkili kombinasyonlar.** `Feature + Attention` (`%56,26`, CE `1,6007`) üç ikili arasında doğrulama doğruluğu en yüksek, çapraz entropisi en düşük koşuydu.
- **Ortalama ağırlık kontrolü.** E6’nın eğitimde ürettiği ortalama ağırlıkları sabitleyen kontrol, seed 42’de hem doğrulamada (`%56,18` ve `%55,94`) hem resmî testte (`%57,37` ve `%56,58`) dinamik yöntemin önündeydi. Öğretmen güveni ve ortalama ağırlıklar 45.000 eğitim görüntüsünde yeniden hesaplandığında yukarıdaki ölçümlerle birebir eşleşti.
- **Doğrulama testleri:** Otomatik testler analitik ortalama ağırlık hesabını, 6 ablation tanımının yapılandırmasını ve tamamlanmış koşuların atlanmasını kontrol etti (**toplam 75 test uyarı vermeden geçti**). [Ablation testleri](tests/test_ablation.py)

## Çoklu Seed Eğitimleri (E1–E6 · `seed=42, 123, 456` · 30 Epoch)

1. **Çoklu seed koşu ve istatistik aracı eklendi.** [multiseed.py](multiseed.py), E1–E6 Student yöntemlerinin tamamını aynı HPO-onaylı `configs/*.yaml` ayarları ve sabit `split_seed=42` veri bölümüyle üç farklı seed (`42`, `123`, `456`) üzerinde eğitip her en iyi checkpoint’i yeniden doğruladı; tüm 18 Student koşusunun özeti `experiments/multiseed/summary.csv` ve `experiments/multiseed/validation_stats.json` dosyalarına kaydedildi. **Toplam 77 otomatik test uyarı vermeden (`-W error`) geçti.** [Multi-seed testleri](tests/test_multiseed.py)
2. **Üç seed tamamlandı.** 18 Student checkpoint’i ve tek Teacher checkpoint’i yeniden yüklenerek kaydedilen en iyi doğrulama metrikleriyle birebir eşleşti. Veri bölümü ve Teacher ağırlıkları Student koşuları boyunca sabit tutuldu.

### 3-Seed Doğrulama Özeti (`5.000` doğrulama görüntüsü, `30` epoch, `Mean ± Std`)

| Deney | Yöntem | `seed=42` | `seed=123` | `seed=456` | Ortalama ± Std | Val CE (Ort ± Std) | Baseline farkı |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | `teacher` (ResNet34) | %75,92 | — | — | **%75,92** | 1,3771 | — |
| E1 | `baseline` | %54,96 | %55,46 | %54,64 | **%55,02 ± 0,41** | 1,6519 ± 0,0175 | — |
| E2 | `response` | %56,24 | %56,48 | %55,52 | **%56,08 ± 0,50** | 2,7485 ± 0,0394 | +1,06 puan |
| E3 | `feature` (`λ=2.0`) | **%58,54** | **%57,78** | **%57,66** | **%57,99 ± 0,48** | **1,5548 ± 0,0142** | **+2,97 puan** |
| E4 | `attention` (`λ=1.0`) | %56,16 | %56,24 | %56,84 | **%56,41 ± 0,37** | 1,6080 ± 0,0171 | +1,39 puan |
| E5 | `hybrid_fixed` | %55,32 | %56,20 | %56,18 | **%55,90 ± 0,50** | 2,3783 ± 0,0493 | +0,88 puan |
| E6 | `hybrid_dynamic` | %55,94 | %57,12 | %55,18 | **%56,08 ± 0,98** | 2,6239 ± 0,0420 | +1,06 puan |

- **3-seed kararlılık gözlemleri:** Beş bilgi aktarımı yönteminin tamamı üç seed ortalamasında baseline’ı (`%55,02 ± 0,41`) geçti. Feature KD (`%57,99 ± 0,48`) tüm üç seed’de birinci oldu ve en düşük doğrulama Cross-Entropy kaybını (`1,5548 ± 0,0142`) korudu. Attention KD (`%56,41 ± 0,37`) ek adaptör parametresi olmadan ikinci sırayı ve en düşük seed-arası varyansı verdi. Dynamic Hybrid (`%56,08 ± 0,98`), Fixed Hybrid’i (`%55,90 ± 0,50`) ortalamada `+0,18` puan geçerek Response KD ile aynı ortalamaya ulaştı ancak en yüksek seed-arası değişkenliği gösterdi.

## Faz 19 · Classification Metrikleri ve Test Değerlendirmesi

1. **Test evaluator modülü yazıldı.** [src/evaluator.py](src/evaluator.py) içindeki `evaluate()` fonksiyonu modelleri `eval()` ve `@torch.no_grad()` altında çalıştırarak Top-1 Accuracy, Macro Precision, Macro Recall, Macro F1 (`zero_division=0`), Top-5 Accuracy, örnek ağırlıklı Test Cross-Entropy kaybı ve `100×100` karışıklık matrisi (`confusion_matrix`) üretiyor.
2. **25 checkpoint’in tamamı ilk kez 10.000 görüntülük CIFAR-100 test kümesinde ölçüldü.** Kök dizindeki [evaluate.py](evaluate.py) Apple MPS üzerinde E0 Teacher, `seed=42, 123, 456` için 18 adet E1–E6 Student ve 6 adet Faz 18 ablation checkpoint’ini toplam **92,3 saniyede** değerlendirdi. Koşu bazlı tüm metrikler [test_metrics_per_run.csv](results/test_metrics_per_run.csv), `seed=42` E0–E6 sınıf/karışıklık özeti [test_confusion_summary.json](results/test_confusion_summary.json) ve tam `100×100` matrisler yerelde `experiments/test_eval/confusion_matrices.npz` dosyasına kaydedildi.
3. **Kayıtlı sonuçlar yeniden ölçüldü.** 25 checkpoint’in resmî test metrikleri ve karışıklık matrisleri birebir eşleşti. Bu checkpoint’ler ve 18 HPO checkpoint’i de 5.000 görüntülük doğrulama bölümünde yeniden ölçüldü. 43 koşunun tamamında kaydedilen en iyi epoch’un doğruluğu ve çapraz entropisi aynı çıktı.

### Ana Modeller Test Metrikleri (`10.000` CIFAR-100 test görüntüsü)

| Deney | Yöntem | Seed | Top-1 Acc | Top-5 Acc | Macro Precision | Macro Recall | Macro F1 | Test CE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | `teacher` (ResNet34) | 42 | **%75,96** | **%94,00** | 0,7611 | 0,7596 | **0,7590** | **1,4003** |
| E1 | `baseline` | 42 | %56,02 | %84,33 | 0,5583 | 0,5602 | 0,5565 | 1,6020 |
| E1 | `baseline` | 123 | %56,29 | %84,74 | 0,5597 | 0,5629 | 0,5593 | 1,6016 |
| E1 | `baseline` | 456 | %56,22 | %84,19 | 0,5629 | 0,5622 | 0,5592 | 1,6167 |
| E2 | `response` | 42 | %56,87 | %84,83 | 0,5631 | 0,5687 | 0,5621 | 2,6582 |
| E2 | `response` | 123 | %57,47 | %85,24 | 0,5723 | 0,5747 | 0,5703 | 2,6390 |
| E2 | `response` | 456 | %56,91 | %84,66 | 0,5693 | 0,5691 | 0,5651 | 2,6719 |
| E3 | `feature` | 42 | **%58,38** | **%86,18** | **0,5836** | **0,5838** | **0,5809** | **1,5205** |
| E3 | `feature` | 123 | **%59,01** | **%85,91** | **0,5894** | **0,5901** | **0,5875** | **1,5027** |
| E3 | `feature` | 456 | **%58,60** | **%85,54** | **0,5879** | **0,5860** | **0,5830** | **1,5245** |
| E4 | `attention` | 42 | %57,17 | %85,28 | 0,5714 | 0,5717 | 0,5685 | 1,5964 |
| E4 | `attention` | 123 | %57,48 | %85,35 | 0,5750 | 0,5748 | 0,5720 | 1,5574 |
| E4 | `attention` | 456 | %56,65 | %84,86 | 0,5671 | 0,5665 | 0,5641 | 1,5706 |
| E5 | `hybrid_fixed` | 42 | %57,20 | %84,42 | 0,5683 | 0,5720 | 0,5661 | 2,3676 |
| E5 | `hybrid_fixed` | 123 | %56,78 | %85,01 | 0,5645 | 0,5678 | 0,5640 | 2,3104 |
| E5 | `hybrid_fixed` | 456 | %56,55 | %84,95 | 0,5632 | 0,5655 | 0,5616 | 2,2859 |
| E6 | `hybrid_dynamic` | 42 | %56,58 | %84,91 | 0,5595 | 0,5658 | 0,5592 | 2,5979 |
| E6 | `hybrid_dynamic` | 123 | %57,04 | %85,21 | 0,5668 | 0,5704 | 0,5652 | 2,5646 |
| E6 | `hybrid_dynamic` | 456 | %56,53 | %84,57 | 0,5634 | 0,5653 | 0,5616 | 2,5702 |

### Faz 18 Ablation Modelleri Test Metrikleri (`seed=42`, `10.000` test görüntüsü)

| Grup | Koşu | Top-1 Acc | Top-5 Acc | Macro F1 | Test CE |
| --- | --- | ---: | ---: | ---: | ---: |
| İkili | `ablation_response_feature_seed42` | %56,65 | %84,95 | 0,5600 | 2,4910 |
| İkili | `ablation_response_attention_seed42` | %56,91 | %85,03 | 0,5634 | 2,4838 |
| İkili | `ablation_feature_attention_seed42` | %57,16 | %85,02 | 0,5673 | 1,5717 |
| Aşama | `ablation_feature_stage2_seed42` | **%58,71** | %85,89 | **0,5839** | 1,5455 |
| Aşama | `ablation_feature_stage3_seed42` | %58,34 | **%86,39** | 0,5801 | **1,5042** |
| Ortalama kontrol | `ablation_dynamic_mean_fixed_seed42` | %57,37 | %85,25 | 0,5678 | 2,5176 |

- **Doğrulanan gözlemler:** Dengeli 100 sınıflı test kümesinde Macro Recall değerleri Top-1 Accuracy ile birebir örtüştü. En sık karıştırılan sınıf çiftleri tüm modellerde aynı üst sınıf içindeki yakın kategorilerde yoğunlaştı (`maple_tree ↔ oak_tree`, `girl ↔ woman ↔ baby`, `bus ↔ streetcar`, `dolphin ↔ whale`); `seed=42` 20-üst-sınıf (coarse) test doğruluğu Teacher’da `%85,32`, Baseline’da `%68,76`, Feature KD’de `%71,23`, Attention KD’de `%70,07`, Response KD ve Dynamic Hybrid’de `%70,10`, Fixed Hybrid’de `%69,96` ölçüldü.
- **Doğrulama testleri:** Otomatik testler analitik Top-1/Top-5, Macro Precision/Recall/F1, `eval()`/`no_grad()` durumu, `100×100` karışıklık matrisi, üst-sınıf doğruluğu ve uçtan uca `evaluate_checkpoints()` akışını doğruladı. **Toplam 81 otomatik test uyarı vermeden (`-W error`) geçti.** [Evaluator testleri](tests/test_evaluator.py)

### ciFAIR-100 ek test değerlendirmesi

ciFAIR-100, CIFAR-100’ün yakın kopyaları değiştirilmiş 10.000 görüntülük test sürümü. Yayımlanan arşiv ve test dosyasının sağlama değerleri doğrulandı. Etiket dizisi resmî test bölümüyle eşleşti ve piksel karşılaştırmasında 927 test görüntüsünün değiştiği görüldü. Resmî testte kullanılan 25 checkpoint, aynı 64×64 değerlendirme dönüşümüyle ve ek eğitim ya da ayar seçimi yapmadan ciFAIR-100’de ölçüldü. [ciFAIR veri yayını](https://cvjena.github.io/cifair/) · [25 koşunun metrikleri](results/cifair100_test_metrics_per_run.csv)

Student satırları `42`, `123` ve `456` seed’lerinin ortalaması ve örnek standart sapmasını gösteriyor. Teacher satırı tek bir checkpoint’e ait. Baseline farkı ciFAIR-100 ortalamaları üzerinden hesaplandı.

| Model | Resmî CIFAR-100 Top-1 | ciFAIR-100 Top-1 | ciFAIR-100 Baseline farkı |
| --- | ---: | ---: | ---: |
| E0 · ResNet34 Teacher | %75,96 | %73,02 | — |
| E1 · MobileNetV2 Baseline | %56,18 ± 0,14 | %52,87 ± 0,21 | — |
| E2 · Response KD | %57,08 ± 0,34 | %54,01 ± 0,36 | +1,14 puan |
| E3 · Feature KD | **%58,66 ± 0,32** | **%55,43 ± 0,36** | **+2,55 puan** |
| E4 · Attention KD | %57,10 ± 0,42 | %54,02 ± 0,35 | +1,14 puan |
| E5 · Fixed Hybrid | %56,84 ± 0,33 | %53,76 ± 0,24 | +0,89 puan |
| E6 · Dynamic Hybrid | %56,72 ± 0,28 | %53,64 ± 0,36 | +0,76 puan |

Feature KD, ciFAIR-100’de üç seed’in her birinde en yüksek ana Student doğruluğunu verdi. Fixed Hybrid test ortalamasında Dynamic Hybrid’in `0,12` puan önündeydi. Seed 42’de, dinamik ortalama ağırlıkları sabitleyen kontrol `%54,47`, Dynamic Hybrid `%53,38` doğruluk verdi. Aynı seed’de yalnız `stage2` ile eğitilen ablation koşusu `%55,53`, iki katmanlı E3 `%55,20` doğruluk verdi.

## Faz 20 · Model Verimliliği Metrikleri

1. **Parametre, dosya boyutu, sıkıştırma oranı ve çıkarım hızı modülü yazıldı.** [src/metrics.py](src/metrics.py) içinde `count_parameters()`, `compression_ratio()`, `parameter_reduction_pct()`, `model_size_mb()`, `knowledge_recovery_rate()` ve Apple MPS senkronizasyonlu `benchmark()` / `benchmark_detailed()` fonksiyonları eklendi.
2. **Student mimarisi ve dosya boyutu doğrulandı.** Seed 42’deki altı E1–E6 checkpoint’i adaptörsüz `StudentModel` mimarisine yüklendi. Her biri **2.351.972 parametre** içeriyor ve **9,20 MiB (`9.642.507` bayt)** yer kaplıyor. `FeatureAdapters` bileşeninin 28.672 parametresi yalnızca eğitimde kullanılıyor.
3. **Apple M2 üzerinde MPS ve CPU ileri geçiş süreleri ölçüldü.** Sentetik `64×64` girdi tensörleri kullanıldı. `batch=1` için 200, `batch=32` için 100 zamanlı yineleme yapıldı. Her ölçümden önce 30 ısınma adımı çalıştırıldı. [CSV ölçümleri](results/efficiency_metrics.csv) · [JSON ölçümleri](results/efficiency_metrics.json)

### Mimari Boyut ve Sıkıştırma Özeti

| Model | Mimari | Parametre | Checkpoint boyutu | Sıkıştırma oranı (`CR`) | Parametre azalması |
| --- | --- | ---: | ---: | ---: | ---: |
| Teacher (E0) | ResNet34 | 21.335.972 | 81,52 MiB | 1,00× | — |
| Student (E1–E6) | MobileNetV2 | **2.351.972** | **9,20 MiB** | **9,07×** | **%88,98** |

### Çıkarım Süresi ve Verimlilik (`64×64` RGB, Apple M2)

| Cihaz | Batch | ResNet34 Teacher (`ms/görüntü`) | MobileNetV2 Student (`ms/görüntü`) | Teacher verimi | Student verimi | Hızlanma |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apple MPS | 1 | 3,798 ms *(med. 3,834)* | **3,098 ms** *(med. 3,084)* | 263,3 img/s | **322,8 img/s** | **1,23×** |
| Apple MPS | 32 | 0,386 ms | **0,245 ms** | 2.591,2 img/s | **4.078,8 img/s** | **1,57×** |
| Apple M2 CPU | 1 | 8,004 ms *(med. 7,846)* | **3,620 ms** *(med. 3,573)* | 124,9 img/s | **276,3 img/s** | **2,21×** |
| Apple M2 CPU | 32 | 3,517 ms | **0,759 ms** | 284,3 img/s | **1.317,8 img/s** | **4,63×** |

- **Tekrar ölçümü.** MobileNetV2 dört koşulda da daha hızlıydı. Batch 1 ve 32 için hızlanma tekrar ölçümünde sırasıyla MPS’te `1,41×` ve `1,54×`, CPU’da `2,22×` ve `5,08×` oldu.
- **Doğrulama testleri:** Otomatik testler exact parametre sayılarını, sıkıştırma oranını, rehberdeki KRR örneğini (`%60,0`), checkpoint boyutunu ve `benchmark()` / `benchmark_detailed()` çıktılarını doğruladı. **Toplam 84 otomatik test uyarı vermeden (`-W error`) geçti.** [Verimlilik testleri](tests/test_metrics.py)

## Faz 21 · Nihai Sonuçların Saklanması, `Mean ± Std`, `KRR` ve Grafikler

1. **Tüm 3-seed test ölçümleri ve verimlilik verileri tek özet tabloda birleştirildi.** [src/reporting.py](src/reporting.py), [test_metrics_per_run.csv](results/test_metrics_per_run.csv) ve [efficiency_metrics.json](results/efficiency_metrics.json) dosyalarından 3 seed (`42, 123, 456`) için `Mean ± Std`, baseline’a göre puan farkı (`ΔAcc`) ve `Knowledge Recovery Rate` (`KRR = (Acc_KD - Acc_Baseline) / (Acc_Teacher - Acc_Baseline) × 100`) metriklerini hesaplayarak [final_results_summary.csv](results/final_results_summary.csv), [final_results_summary.json](results/final_results_summary.json) ve [ablation_test_results.csv](results/ablation_test_results.csv) dosyalarını üretti.
2. **Dört karşılaştırma grafiği üretildi.** 3-seed doğruluk & KRR ([accuracy_comparison.png](results/figures/accuracy_comparison.png)), 30 epoch doğrulama eğrileri ([training_curves_seed42.png](results/figures/training_curves_seed42.png)), Faz 18 ablation test karşılaştırması ([ablation_comparison.png](results/figures/ablation_comparison.png)) ve 20-üst-sınıf normalize karışıklık matrisleri ([confusion_matrix_coarse.png](results/figures/confusion_matrix_coarse.png)) `results/figures/` altına kaydedildi.

### Nihai CIFAR-100 Test Karşılaştırma Tablosu (`10.000` test görüntüsü, `3` seed `Mean ± Std`)

| Deney | Model | Top-1 Acc (`Ort ± Std`) | Macro F1 (`Ort ± Std`) | Top-5 Acc (`Ort ± Std`) | Test CE (`Ort ± Std`) | Baseline Farkı | KRR (%) | Parametre |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | Teacher (ResNet34) | **%75,96** | **0,7590** | **%94,00** | **1,4003** | — | — | 21.335.972 |
| E1 | Baseline | %56,18 ± 0,14 | 0,5583 ± 0,0016 | %84,42 ± 0,29 | 1,6067 ± 0,0086 | 0,00 puan | %0,00 | 2.351.972 |
| E2 | Response KD | %57,08 ± 0,34 | 0,5658 ± 0,0041 | %84,91 ± 0,30 | 2,6564 ± 0,0165 | +0,91 puan | %4,58 | 2.351.972 |
| E3 | **Feature KD** | **%58,66 ± 0,32** | **0,5838 ± 0,0033** | **%85,88 ± 0,32** | **1,5159 ± 0,0116** | **+2,49 puan** | **%12,57** | 2.351.972 |
| E4 | Attention KD | %57,10 ± 0,42 | 0,5682 ± 0,0040 | %85,16 ± 0,27 | 1,5748 ± 0,0198 | +0,92 puan | %4,67 | 2.351.972 |
| E5 | Fixed Hybrid | %56,84 ± 0,33 | 0,5639 ± 0,0023 | %84,79 ± 0,32 | 2,3213 ± 0,0419 | +0,67 puan | %3,37 | 2.351.972 |
| E6 | Dynamic Hybrid | %56,72 ± 0,28 | 0,5620 ± 0,0031 | %84,90 ± 0,32 | 2,5776 ± 0,0179 | +0,54 puan | %2,73 | 2.351.972 |

![CIFAR-100 3-Seed Test Doğruluğu ve KRR Karşılaştırması](results/figures/accuracy_comparison.png)

![30 Epoch Doğrulama Eğrileri (seed=42)](results/figures/training_curves_seed42.png)

![Faz 18 Ablation Test Karşılaştırması (seed=42)](results/figures/ablation_comparison.png)

![20-Üst-Sınıf Normalize Karışıklık Matrisleri](results/figures/confusion_matrix_coarse.png)

- **Feature KD.** Üç seed’in her birinde en yüksek Student test doğruluğunu verdi. Ortalama `+2,49` yüzde puanlık kazanç, Teacher ile Baseline arasındaki farkın `%12,57`’sine karşılık geliyor.
- **Sabit ve dinamik hibrit.** Dynamic Hybrid, üç seed ortalamasında Fixed Hybrid’den doğrulamada `0,18` puan yüksek, resmî testte `0,13` puan ve ciFAIR-100’de `0,12` puan düşük sonuç verdi. İlk batch’te Response kaybı yaklaşık `48,48`, Feature kaybı `1,00`, Attention kaybı `0,31` olarak ölçüldü. Etkin Feature katsayısı E3’te `2,0`, E5’te `0,33`, E6’da ortalama `0,15` oldu. Karşılaştırılan koşullarda ağırlıklandırma kuralı ve kayıpların etkin ölçekleri birlikte değişti.
- **Raporlar yeniden üretildi.** Nihai özet CSV/JSON dosyaları, ablation CSV’si ve dört rapor grafiği yeniden üretildiğinde depodaki dosyalarla bayt düzeyinde eşleşti.
- **Doğrulama testleri:** Otomatik testler `Mean ± Std`, `KRR` hesabını ve uçtan uca CSV/JSON/PNG üretim hattını doğruladı. **Toplam 86 otomatik test uyarı vermeden (`-W error`) geçti.** [Raporlama testleri](tests/test_reporting.py)

### Resmî test bölümünde kalibrasyon ölçümü

19 ana checkpoint için (`1` Teacher ve `18` Student), `T=1` olasılıklarıyla Top-1 ECE ve çok sınıflı Brier skoru hesaplandı. ECE, güven ile doğruluk arasındaki farkı 15 eşit genişlikli güven aralığında ölçüyor. Brier skoru, sınıf olasılıkları ile gerçek etiketten türetilen hedef olasılıklar arasındaki kare farkları sınıflar boyunca topluyor ve örnekler üzerinde ortalıyor. Tablodaki Student değerleri üç seed ortalaması. [Checkpoint bazında ölçümler](results/cifar100_calibration_15bins.csv) · [ECE yöntemi](https://proceedings.mlr.press/v70/guo17a.html)

| Model | Test çapraz entropisi ↓ | ECE ↓ | Brier skoru ↓ |
| --- | ---: | ---: | ---: |
| E0 · Teacher | 1,4003 | %15,73 | 0,3891 |
| E1 · Baseline | 1,6067 | **%5,80** | 0,5712 |
| E2 · Response KD | 2,6564 | %27,30 | 0,6731 |
| E3 · Feature KD | **1,5159** | %6,45 | **0,5426** |
| E4 · Attention KD | 1,5748 | %6,54 | 0,5593 |
| E5 · Fixed Hybrid | 2,3213 | %23,32 | 0,6450 |
| E6 · Dynamic Hybrid | 2,5776 | %26,65 | 0,6714 |

Student modelleri arasında en düşük çapraz entropi ve Brier skoru Feature KD’ye, en düşük 15 aralıklı ECE Baseline’a ait.

## Faz 22 · Explainable AI: Grad-CAM Karşılaştırması

1. **Grad-CAM üretim ve uzamsal benzerlik modülü yazıldı.** [src/explainability.py](src/explainability.py) içindeki `generate_gradcam()`, seçilen hedef sınıfın skoru üzerinden `stage2` özellik haritasına geri yayılım yaparak kanal ağırlıklı ReLU aktivasyon haritasını `64×64` çözünürlüğe çift doğrusal enterpolasyonla büyütüyor ve `[0, 1]` aralığına normalize ediyor.
2. **Dört rehber kategorisinden 8 CIFAR-100 test görüntüsü tüm 7 modelle (`seed=42`) görselleştirildi.** Aynı hedef sınıf (gerçek etiket) için Teacher (E0), Baseline (E1), Response KD (E2), Feature KD (E3), Attention KD (E4), Fixed Hybrid (E5) ve Dynamic Hybrid (E6) haritaları [gradcam_comparison.png](results/figures/gradcam_comparison.png) ve [gradcam_cases.csv](results/gradcam_cases.csv) dosyalarına kaydedildi:
   - **Kategori 1 (Tüm modeller doğru):** `#9282 skunk`, `#9556 bicycle` (`bicycle` örneğinde Attention KD, Teacher’ın `stage2` odak haritasıyla `cos=0,78` uyum gösterdi).
   - **Kategori 2 (Teacher doğru, Baseline yanlış):** `#751 camel` (Baseline/Response/Fixed Hybrid `bottle`, Dynamic Hybrid `pear` tahmin ederken Feature KD ve Attention KD doğru `camel` tahminini geri kazandı), `#303 beetle` (Baseline `bee`, Dynamic Hybrid `cockroach` tahmin ederken Response/Feature/Attention/Fixed Hybrid doğru `beetle` verdi).
   - **Kategori 3 (Dynamic Hybrid doğru, Baseline yanlış):** `#6440 bottle` (Baseline `can`), `#7232 aquarium_fish` (Baseline `pear`, Fixed Hybrid `orange`).
   - **Kategori 4 (Dynamic Hybrid yanlış):** `#8170 cup` (Dynamic Hybrid `bowl` tahmin ederken diğer 6 modelin tamamı doğru `cup` verdi; bu örnekte E5 ve E6’nın `stage2` ReLU Grad-CAM haritaları sıfıra çöktü), `#17 wolf` (Teacher/Response/Fixed Hybrid `wolf` tahmin ederken Baseline/Attention/Dynamic Hybrid `mouse`, Feature KD `squirrel` tahmin etti).
3. **200 tabakalı test görüntüsünde (sınıf başına 2 görüntü) nicel Teacher–Student odak hizalaması ölçüldü.** Her Student modelinin `stage2` Grad-CAM haritası, aynı görüntü ve gerçek sınıf için ResNet34 Teacher’ın `stage2` Grad-CAM haritasıyla Cosine Similarity ve Pearson Korelasyonu üzerinden karşılaştırıldı ([gradcam_alignment_summary.csv](results/gradcam_alignment_summary.csv), [gradcam_alignment.png](results/figures/gradcam_alignment.png)).

### Teacher–Student `stage2` Grad-CAM Uzamsal Hizalama Özeti (`200` test görüntüsü, `seed=42`)

| Deney | Yöntem | Cosine Similarity (`Ort ± Std`) | Pearson Korelasyonu (`Ort ± Std`) |
| --- | --- | ---: | ---: |
| E1 | Baseline | 0,4812 ± 0,2071 | 0,1387 ± 0,2840 |
| E2 | Response KD | 0,4600 ± 0,1969 | 0,1291 ± 0,2595 |
| E3 | **Feature KD** | 0,4798 ± 0,2085 | **0,1513 ± 0,2699** |
| E4 | **Attention KD** | **0,4843 ± 0,2229** | 0,1433 ± 0,2780 |
| E5 | Fixed Hybrid | 0,4082 ± 0,2531 | 0,1113 ± 0,2576 |
| E6 | Dynamic Hybrid | 0,3768 ± 0,2616 | 0,1145 ± 0,2570 |

![7 Model Grad-CAM Karşılaştırması (4 Kategori, 8 Test Görüntüsü)](results/figures/gradcam_comparison.png)

![200 Test Görüntüsünde Teacher-Student Grad-CAM Hizalaması](results/figures/gradcam_alignment.png)

- **Ölçülen harita benzerliği.** 200 görüntüde en yüksek Student kosinüs ortalaması Attention KD’de (`0,4843`), Pearson ortalaması Feature KD’de (`0,1513`) ölçüldü. Bu değerler aynı hedef sınıf için `stage2` haritalarının uzamsal hizalamasını gösteriyor. İki CSV, özet JSON ve iki Grad-CAM grafiği yeniden üretildiğinde depodaki dosyalarla birebir eşleşti.
- **Doğrulama testleri:** Otomatik testler Teacher ve Student için `(64, 64)` sonlu `[0, 1]` Grad-CAM çıktısını, `@torch.no_grad()` içinden güvenli çağrımı, gradyan temizliğini, benzerlik metriklerini ve 4 kategori seçim mantığını doğruladı. **Toplam 91 otomatik test uyarı vermeden (`-W error`) geçti.** [Explainability testleri](tests/test_explainability.py)

## Faz 23 · Donanım Yönetimi ve Ölçülen Kaynak Kullanımı

1. **Eğitimler 16 GiB birleşik belleğe sahip Apple M2’de tamamlandı.** macOS arm64, PyTorch `2.16.0` ve MPS kullanıldı. Tam eğitimler `64×64` giriş, `batch_size=32`, `num_workers=0`, `pin_memory=False` ve `float32` ile sırayla çalıştırıldı. Bilgi aktarımı koşularında Teacher donduruldu.
2. **MPS bellek ölçümü iki sentetik optimizer adımında alındı.** Aşağıdaki değerler, geri yayılım ve AdamW güncellemesinden hemen sonra örneklenen en yüksek MPS tensör ve sürücü bellek değerlerini gösteriyor. Ölçüm kapsamı bu iki adım ve 16 GiB donanımla sınırlı. Eğitim süreleri `history.csv` dosyalarındaki epoch süreleri toplanarak hesaplandı. [Ölçüm kodu](src/hardware_report.py) · [JSON raporu](results/hardware_summary.json) · [CSV raporu](results/hardware_summary.csv)

### Eğitim Adımı MPS Bellek Kullanımı (AdamW Durumları Dahil)

| Yöntem | Batch boyutu | MPS ayrılan tensör belleği (MiB) | MPS sürücü belleği (MiB) |
| --- | ---: | ---: | ---: |
| `teacher` (ResNet34) | 32 | 335,15 | 515,30 |
| `baseline` (MobileNetV2) | 32 | 40,83 | 494,09 |
| `response` (Student + Teacher) | 32 | 123,99 | 1.270,27 |
| `feature` (Student + Teacher + Adapters) | 32 | 125,43 | 1.182,39 |
| `attention` (Student + Teacher) | 32 | 125,24 | 1.182,27 |
| `hybrid_fixed` (Student + Teacher + Adapters) | 32 | 125,43 | 1.182,39 |
| `hybrid_dynamic` (Student + Teacher + Adapters) | 32 | 125,68 | 1.190,39 |
| `hybrid_dynamic` (Student + Teacher + Adapters) | 16 | 123,70 | 1.190,42 |

### Ölçülen Toplam Eğitim Süreleri (`43` Eğitim, `930` Epoch)

| Aşama | Eğitim sayısı | Toplam epoch | Ölçülen süre | Ortalama epoch süresi |
| --- | ---: | ---: | ---: | ---: |
| Faz 7 · E0 Teacher (`ResNet34`, `seed=42`) | 1 | 30 | 49,7 dk (0,83 sa) | 99,4 s |
| Faz 8 · E1 Baseline (`MobileNetV2`, `seed=42`) | 1 | 30 | 29,4 dk (0,49 sa) | 58,9 s |
| Faz 17 · HPO (`18` deneme × `10` epoch) | 18 | 180 | 243,9 dk (4,06 sa) | 81,3 s |
| Faz 17 · E2–E6 Tam Eğitim (`seed=42`) | 5 | 150 | 191,1 dk (3,19 sa) | 76,4 s |
| Faz 18 · Ablation Study (`6` × `30` epoch) | 6 | 180 | 236,4 dk (3,94 sa) | 78,8 s |
| Çoklu Seed · E1–E6 (`seed=123`) | 6 | 180 | 210,7 dk (3,51 sa) | 70,2 s |
| Çoklu Seed · E1–E6 (`seed=456`) | 6 | 180 | 237,3 dk (3,95 sa) | 79,1 s |
| **Toplam** | **43** | **930** | **1.198,4 dk (19,97 sa)** | **77,3 s** |

E1–E6’nın üç seed’deki 540 epoch’u toplam **11,14 saat** sürdü. Ortalama epoch süresi **1,24 dakika** oldu.

## Faz 24–25 · Uygulama Özeti ve Master Checklist (`25/25`)

Rehberdeki 6 uygulama aşaması (Altyapı ve veri → Teacher ve Baseline → Knowledge Distillation → Hibrit algoritma → Deneysel çalışmalar → Analiz) sırayla tamamlandı ve 25 maddelik Master Checklist’in tamamı doğrulandı:

### Altyapı (`4/4`)
- [x] Python ortamı ve MPS kurulumu ([src/utils.py](src/utils.py), [requirements.txt](requirements.txt))
- [x] CIFAR-100 indirme ([src/dataset.py](src/dataset.py))
- [x] Stratified Split (`45.000` train / `5.000` val / `10.000` test, `split_seed=42`)
- [x] Preprocessing ve DataLoader (`64×64`, ImageNet norm, `batch_size=32`, [tests/test_dataset.py](tests/test_dataset.py))

### Modeller (`4/4`)
- [x] ResNet34 Teacher implementasyonu ([src/models/teacher.py](src/models/teacher.py), [tests/test_teacher.py](tests/test_teacher.py))
- [x] Teacher eğitimi ve checkpoint (`checkpoints/teacher_best.pth`, test `%75,96`, [src/train_teacher.py](src/train_teacher.py))
- [x] MobileNetV2 implementasyonu ([src/models/student.py](src/models/student.py), [tests/test_student.py](tests/test_student.py))
- [x] Baseline Student eğitimi (`checkpoints/student_baseline_seed42.pth`, 3-seed test `%56,18 ± 0,14`, [src/train_baseline.py](src/train_baseline.py))

### Knowledge Distillation (`7/7`)
- [x] Response-Based Loss ([src/losses/response_loss.py](src/losses/response_loss.py), [tests/test_response_loss.py](tests/test_response_loss.py))
- [x] Feature Adapter (`32→128`, `96→256`, `28.672` eğitim parametresi, [src/models/adapters.py](src/models/adapters.py))
- [x] Feature-Based Loss ([src/losses/feature_loss.py](src/losses/feature_loss.py), [tests/test_feature_loss.py](tests/test_feature_loss.py))
- [x] Attention-Based Loss ([src/losses/attention_loss.py](src/losses/attention_loss.py), [tests/test_attention_loss.py](tests/test_attention_loss.py))
- [x] Fixed Hybrid Loss ([src/losses/hybrid_loss.py](src/losses/hybrid_loss.py), [tests/test_hybrid_loss.py](tests/test_hybrid_loss.py))
- [x] Entropy-Based Dynamic Weighting (`teacher_confidence`, `dynamic_weights`, [src/losses/hybrid_loss.py](src/losses/hybrid_loss.py))
- [x] Dynamic Hybrid Loss (`dynamic_hybrid_loss`, [src/losses/hybrid_loss.py](src/losses/hybrid_loss.py))

### Deneysel Çalışmalar (`5/5`)
- [x] Smoke Test (`10` rehber kontrolü + `8` MPS 2-epoch koşusu, [tests/test_smoke.py](tests/test_smoke.py))
- [x] Hyperparameter Optimization (`5` adım, `18` deneme × `10` epoch, [hpo.py](hpo.py), [tests/test_hpo.py](tests/test_hpo.py))
- [x] Ablation Study (`6` × `30` epoch: ikili, aşama ve ortalama ağırlık kontrolü, [ablation.py](ablation.py), [tests/test_ablation.py](tests/test_ablation.py))
- [x] Çoklu seed eğitimleri (`seed=42, 123, 456`, `18` Student × `30` epoch, [multiseed.py](multiseed.py), [tests/test_multiseed.py](tests/test_multiseed.py))
- [x] Test evaluator (`25` checkpoint değerlendirmesi, [src/evaluator.py](src/evaluator.py), [evaluate.py](evaluate.py), [tests/test_evaluator.py](tests/test_evaluator.py))

### Analiz (`5/5`)
- [x] Accuracy, Precision, Recall ve F1 ([results/test_metrics_per_run.csv](results/test_metrics_per_run.csv))
- [x] Top-5 Accuracy ([results/final_results_summary.csv](results/final_results_summary.csv))
- [x] Parametre ve inference analizi (`CR 9,07×`, MPS/CPU benchmark, [src/metrics.py](src/metrics.py), [results/efficiency_metrics.csv](results/efficiency_metrics.csv))
- [x] Grad-CAM karşılaştırması (`8` vaka + `200` görüntü hizalaması, [src/explainability.py](src/explainability.py), [results/figures/gradcam_comparison.png](results/figures/gradcam_comparison.png))
- [x] Nihai sonuçların saklanması (`Mean ± Std`, `KRR`, `6` grafik, CSV/JSON raporlar, [src/reporting.py](src/reporting.py), [results/final_results_summary.json](results/final_results_summary.json))

Tüm modüller, raporlama araçları ve canlı tarayıcı demosu için **94 otomatik test** `python -m pytest -q -W error` ile geçti. Depoda kod, yapılandırmalar ve sonuç tabloları yer alıyor. Tam değerlendirme ve demo yerel CIFAR-100 verisini ve checkpoint’leri kullanıyor. Eğitim geçmişleri de yerelde saklanıyor. [Git dışlama kuralları](.gitignore)

### IEEE konferans makalesi

- [Makale](paper/main.tex), deney protokolünü, sınıflandırma ve kalibrasyon sonuçlarını, ablation karşılaştırmasını ve Grad-CAM örneklerini IEEE konferans US Letter biçiminde sunuyor. Özet araştırma sorusunu, deney düzenini ve ana bulguyu veriyor. İlgili çalışmalar bölümü karşılaştırılan üç bilgi aktarımı yaklaşımını doğrudan tanımlıyor. Tek yazarlı anlatımla yöntemlerin gerekçeleri, deney kontrollerinin işlevi ve ölçütlerin anlamı açıklandı. Sonuç ve tartışma bölümleri, Feature KD kazanımını, kalibrasyon farklarını ve dinamik ağırlıklandırma bulgularının sınırlarını yorumlayacak biçimde genişletildi. Beş sayfalık Overleaf sürümü sıfır derleme hatası ve uyarıyla doğrulandı. [Overleaf projesi](https://www.overleaf.com/project/6b3346c035e391670d7cc64a)
- [Taslak denetimi ve kaynakça kontrolü](paper/denetim.md), Word taslağındaki iddiaları kod ve deney kayıtlarıyla karşılaştırıyor. Nihai dinamik ayar, ilk batch gradyan tanılaması ve tek-seed ortalama ağırlık kontrolünün sonuç kapsamları makalede belirtildi. Güncel makaledeki 17 kaynağın her biri Web of Science All Databases kapsamında doğrulanabilir. CIFAR-100 tanımı ciFAIR veri yayınına, Brier skoru tanımı Gneiting ve Raftery’ye bağlandı. Dört ICLR çalışmasının WoS’ta bulunan ön baskı kimlikleri kaynakçaya eklendi ve Overleaf PDF’sinde atıf sırası doğrulandı. [ciFAIR WoS kaydı](https://www.webofscience.com/wos/alldb/full-record/WOS:000551247200018) · [Gneiting ve Raftery WoS kaydı](https://www.webofscience.com/wos/alldb/full-record/WOS:000244361000032)
- Makale doğrulamasında 25 checkpoint iki testte de yeniden değerlendirildi. Resmî CIFAR-100 metrik CSV’si ve karışıklık özeti depodaki dosyalarla birebir, ciFAIR-100 metrikleri kayıt hassasiyetinde eşleşti. ciFAIR test arşivi, etiket sırası ve 927 değişen görüntü yeniden doğrulandı. Otomatik test paketi 94/94 geçti.

### Proje sunumu

- 13 slaytlık sunum, üç bilgi aktarımı yöntemini ve bunların sabit ve dinamik birleşimlerini tanıtıyor. Test sonuçlarını, bileşen deneylerini, kalibrasyonu, Grad-CAM örneklerini ve model verimliliğini özetliyor. PDF’nin sayfa sayısı ve slayt metinleri güncel sunumla karşılaştırılarak doğrulandı.

## Canlı Tarayıcı Demosu (Localhost)

[demo.py](demo.py), CIFAR-100’ün resmî test bölümünden seçilen görüntülerde eğitilmiş yerel checkpoint’lerle canlı tahmin çalıştırıyor. Depo kökünden başlatıldı.

```bash
source .venv/bin/activate
python demo.py
```

Komut çalıştırıldığında yerel sunucu **`http://127.0.0.1:8000`** adresinde açılır (otomatik tarayıcı açmak için `python demo.py --open-browser`, farklı port için `--port 8080` verilebilir; durdurmak için terminalde `Ctrl+C`).

- **Sunum galerisi:** Açık tema, iki sütunlu yerleşim; sol panelde Faz 22’den **Öne Çıkanlar**, **Rastgele 12** görsel galerisi ve yalnızca metinden oluşan kaydırılabilir **100 Sınıf** listesi (sınıfa tıklayınca o sınıftan rastgele test örneği çalışır; klavyede `← / →` ok tuşlarıyla da geçiş desteklenir).
- **Desteklenen modlar:** Üst çubuktaki tek tık geçişli `5 Model`, `Tek Student (Feature KD · 9,20 MiB)` ve `Tüm 7 Model` görünümleri ile `Grad-CAM` anahtarı.
- **Canlı çıktılar.** Gerçek sınıf ve üst-sınıf bilgisi, model başına Top-5 olasılıkları, çıkarım süresi (`ms`) ve tahmin edilen sınıf için `stage2` Grad-CAM haritası gösteriliyor. Demo, Feature KD için `seed=123`, diğer Student’lar için `seed=42` checkpoint’lerini kullanıyor. Chrome’da 5, 1 ve 7 model görünümleri, galeri ve ısı haritaları doğrulandı. [Demo testleri](tests/test_demo.py)
