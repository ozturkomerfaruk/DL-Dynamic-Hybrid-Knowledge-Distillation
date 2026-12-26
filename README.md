# DL-Dynamic-Hybrid-Knowledge-Distillation

Bu projenin araştırma sorusu, ResNet34 Teacher modelinin bilgisini CIFAR-100 üzerinde daha küçük bir MobileNetV2 Student modeline aktarırken, Teacher'ın tahmin belirsizliğine göre örnek bazında ağırlıklandırılan hibrit Knowledge Distillation'ın bağımsız ve sabit ağırlıklı yöntemlere göre daha iyi sınıflandırma performansı sağlayıp sağlayamadığıdır.

**Rehberdeki ilerleme:** Faz 0–2 kapsamında problem, deney ve veri tasarımı belirlendi. Kod tarafında **Faz 3 — Geliştirme Ortamı** tamamlandı.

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

## Geliştirme kaydı

Tamamlanan işleri ve gerekçelerini proje değişiklikleriyle birlikte kayda almak için [AGENTS.md](AGENTS.md) eklendi.
