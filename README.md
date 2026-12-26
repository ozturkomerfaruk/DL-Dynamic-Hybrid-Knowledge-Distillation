# DL-Dynamic-Hybrid-Knowledge-Distillation

Bu projenin araştırma sorusu, ResNet34 Teacher modelinin bilgisini CIFAR-100 üzerinde daha küçük bir MobileNetV2 Student modeline aktarırken, Teacher'ın tahmin belirsizliğine göre örnek bazında ağırlıklandırılan hibrit Knowledge Distillation'ın bağımsız ve sabit ağırlıklı yöntemlere göre daha iyi sınıflandırma performansı sağlayıp sağlayamadığıdır.

Faz 0–2 kapsamında problem, deney ve veri tasarımı belirlendi. Geliştirme ortamı kuruldu, CIFAR-100 veri altyapısı doğrulandı ve **Faz 5 — ResNet34 Teacher** gerçek veriyle MPS üzerinde doğrulandı.

## Faz 0–2 · Araştırma ve deney tasarımı

- **Bilgi aktarım problemi tanımlandı.** Student'ın gerçek etiketlerin yanında Teacher'ın sınıf tahminlerinden ve ara katman temsillerinden nasıl yararlanabileceği araştırmanın odağı olarak belirlendi.
- **Model rolleri ve deney grupları belirlendi.** ResNet34 Teacher, MobileNetV2 Student olarak seçildi. Bilgi aktarım yöntemlerinin etkisini aynı mimaride karşılaştırabilmek için yalnızca gerçek etiketlerle eğitilen MobileNetV2, baseline olarak tanımlandı. Sabit ağırlıklı hibrit yöntem, dinamik ağırlıklandırmanın etkisini karşılaştırmak için kontrol olarak seçildi.
- **Veri stratejisi belirlendi.** CIFAR-100 için sınıf oranlarını koruyan 45.000 eğitim ve 5.000 doğrulama örneği ile CIFAR-100'ün orijinal 10.000 örneklik test kümesi esas alındı. Doğrulama kümesinin model seçiminde, test kümesinin nihai değerlendirmede kullanılması kararlaştırıldı. Ara katmanlarda daha büyük uzamsal özellik haritaları elde etmek için giriş boyutu 64×64 olarak seçildi.

## Faz 3 · Geliştirme ortamı ve proje iskeleti

- **Python ortamı kuruldu.** Apple Silicon üzerinde yerel çalışan Python 3.12 ile izole `.venv` oluşturuldu. Ortamı aynı paket sürümleriyle kurabilmek için bağımlılıklar [requirements.txt](requirements.txt) dosyasında sabitlendi.
- **Ortak yardımcılar eklendi.** Rastgelelik tohumunu ayarlama, MPS varsa onu yoksa CPU'yu seçme ve MPS üzerinde ayrılan belleği okuma işlemleri [src/utils.py](src/utils.py) içinde toplandı. Aynı dosya cihazı doğrulamak için küçük bir tensör çarpımı çalıştırıyor.
- **Modüler klasör iskeleti oluşturuldu.** Model, kayıp ve test koduna ayrı yer açmak için `src/models/`, `src/losses/` ve `tests/` paketleri tanımlandı. `data/`, `checkpoints/`, `experiments/` ve `results/` klasörleri `.gitkeep` ile depoya eklendi. Yerel ortamı, veri dosyalarını, model ağırlıklarını ve deney loglarını Git dışında tutmak için [.gitignore](.gitignore) düzenlendi.

### Depoya eklenen deney yapılandırmaları

Deney ayarlarını koddan bağımsız tutmak için E0–E6 için yedi YAML dosyası eklendi. Ortak başlangıç ayarları olarak `image_size=64`, `val_size=0.1`, `split_seed=42`, `batch_size=32`, `num_workers=0` ve `pin_memory=false` kaydedildi. Eğitim seed'i `42`, epoch sayısı `30` olarak tanımlandı.

| Deney | Yapılandırma |
| --- | --- |
| E0 · ResNet34 Teacher | [teacher.yaml](configs/teacher.yaml) |
| E1 · MobileNetV2 supervised baseline | [baseline.yaml](configs/baseline.yaml) |
| E2 · Response KD | [response.yaml](configs/response.yaml) |
| E3 · Feature KD | [feature.yaml](configs/feature.yaml) |
| E4 · Attention KD | [attention.yaml](configs/attention.yaml) |
| E5 · Sabit ağırlıklı hibrit KD | [hybrid_fixed.yaml](configs/hybrid_fixed.yaml) |
| E6 · Entropiye dayalı dinamik hibrit KD | [hybrid_dynamic.yaml](configs/hybrid_dynamic.yaml) |

### Doğrulama

Apple M2 üzerinde Python 3.12.15 (`arm64`) ve PyTorch 2.16.0 ile `Device: mps` çıktısı alındı ve 3×3 tensör çarpımı tamamlandı. `python -m pip check` bağımlılık uyuşmazlığı bulmadı. Kurulu paket sürümlerinin `requirements.txt` ile eşleştiği ve yedi YAML dosyasının okunabildiği doğrulandı.

```bash
source .venv/bin/activate
python -m src.utils
python -m pip check
```

## Faz 4 · CIFAR-100 veri altyapısı

- **Veri yükleme.** Resmî CIFAR-100 arşivi Torchvision ile `data/` altına indirildi ve açıldı. [src/dataset.py](src/dataset.py), yükleyicileri her çalıştırmada arşivi yeniden indirmemek için yerel dosyaları kullanıyor. [CIFAR-100 veri kümesi](https://cave.cs.toronto.edu/kriz/cifar.html)
- **Görüntü ön işleme.** Eğitimde örnek çeşitliliği için rastgele kırpma ve yatay çevirme eklendi. Doğrulama ve test aynı sabit ön işlemeyi kullanıyor. Bütün görüntüler 64×64 boyutuna getirilip tensöre dönüştürülüyor ve Teacher için seçilen ImageNet ağırlıklarıyla uyumlu biçimde normalize ediliyor.
- **Veri bölme.** Orijinal eğitim kümesi `split_seed=42` ile sınıf oranları korunarak %90 eğitim ve %10 doğrulama olarak bölünüyor. Doğrulamaya ayrı bir veri nesnesi verildiği için eğitimdeki rastgele dönüşümler doğrulamaya uygulanmıyor. CIFAR-100'ün orijinal test bölümü ayrı bir yükleyicide kullanılıyor.
- **DataLoader ayarları.** Rehberdeki başlangıç bellek ayarları `make_loaders()` varsayılanlarına aktarıldı (`batch_size=32`, `num_workers=0`, `pin_memory=False`). Eğitim örneklerinin sırasını yeniden üretebilmek için karıştırma işlemi veri bölümünden bağımsız bir seed (`seed=42`) ile başlatılıyor. Doğrulama ve test sıralı okunuyor.

### Gerçek veriyle doğrulama

Eğitim ve doğrulama indekslerinin çakışmadığı ve orijinal 50.000 eğitim örneğinin tamamını kapsadığı doğrulandı. Üç bölümün her birinde 100 sınıf bulundu.

| Bölüm | Görüntü sayısı | Sınıf başına görüntü |
| --- | ---: | ---: |
| Eğitim | 45.000 | 450 |
| Doğrulama | 5.000 | 50 |
| Test | 10.000 | 100 |

Her yükleyicinin ilk batch'i `(32, 3, 64, 64)` biçiminde `float32` görüntü tensörleri ve `(32,)` biçiminde `int64` etiketler döndürdü. Eğitim seed'i `42`'den `123`'e değiştirildiğinde karıştırma sırası değişti ve veri bölümü sabit kaldı. Doğrulama ve test batch'leri tekrar okunduğunda birebir aynı çıktı alındı.

Veri bölümünü ve değerlendirme dönüşümlerini indirme gerektirmeden kontrol eden iki [otomatik test](tests/test_dataset.py) eklendi. İki test de geçti.

```bash
source .venv/bin/activate
python -m src.dataset
python -m pytest -q
```

## Faz 5 · ResNet34 Teacher

- **Ön eğitim ve sınıflandırma katmanı.** ResNet34'ün artık bağlantılı gövdesi, önceden öğrenilmiş görüntü temsillerinden yararlanmak için Torchvision'ın ImageNet ağırlıklarıyla (`IMAGENET1K_V1`) başlatıldı. Son `fc` katmanı CIFAR-100'ün 100 sınıfına uyacak şekilde yeniden oluşturuldu. [Teacher modeli](src/models/teacher.py)
- **Ara katmanlar.** Model, sınıf logitlerinin yanında `layer2` ve `layer3` özellik haritalarını `stage2` ve `stage3` olarak döndürüyor. Bu iki katman, farklı uzamsal çözünürlüklerden bilgi aktarımında kullanılabilmeleri için seçildi.

### Doğrulama

Modelin gövdesindeki ağırlıkların ImageNet arşiviyle eşleştiği doğrulandı. E0 ayarlarıyla 32 gerçek CIFAR-100 doğrulama görüntüsü Apple MPS üzerinde modelden geçirildi. Modelde 21.335.972 parametre sayıldı.

| Çıktı | Tensör boyutu |
| --- | --- |
| Sınıf logitleri | `(32, 100)` |
| `stage2` özellik haritası | `(32, 128, 8, 8)` |
| `stage3` özellik haritası | `(32, 256, 4, 4)` |

Ağırlık indirmeden çıktı boyutlarını ve logitlerin aynı ResNet34 ileri geçişiyle eşleştiğini kontrol eden bir test eklendi. Üç otomatik test de geçti. [Teacher testi](tests/test_teacher.py)
