# 3B Nokta Bulutlarında Kusurlu Ürün Tespiti: PointNet Tabanlı Geometrik Anomali Analizi

**Derin Öğrenme Final Projesi - 2026**

## 1. Proje Amacı

Bu proje, endüstriyel kalite kontrol uygulamaları için sentetik 3B nokta bulutu verilerinde hem nesne sınıflandırması hem de geometrik kusur/anomali tespitini gerçekleştiren bir derin öğrenme sistemi geliştirmeyi amaçlamaktadır. PointNet tabanlı multi-task öğrenme mimarisi kullanılarak, tek bir modelle iki farklı görev başarıyla çözülmektedir.

## 2. Proje Özeti

Bu proje, sentetik olarak oluşturulan 3B nokta bulutu parçalarında hem nesne sınıfını hem de kusurlu/normal durumunu PointNet tabanlı bir multi-task model ile tahmin eder. Sistem aşağıdaki özellikleri içerir:

- **10 Farklı Nesne Sınıfı**: BoxPart, CylinderPart, ConePart, GearDisk, BracketPart, PipePart, RingPart, TJointPart, LProfilePart, WheelLikePart
- **10 Kusur Tipi**: missing_part, deformation, local_noise, scale_distortion, surface_bump, surface_dent, hole_defect, edge_damage, warped_axis, partial_collapse
- **Multi-Task Öğrenme**: Hem nesne sınıflandırma hem de kusur tespiti
- **Sentetik Veri Seti**: Dışarıdan veri indirmeye gerek yok, Python ile üretilir
- **Open3D Görselleştirme**: Normal (yeşil) ve kusurlu (kırmızı) örneklerin 3D gösterimi

## 3. Kullanılan Yöntem

### 3.1 PointNet Mimarisi

PointNet, Qi et al. (2017) tarafından önerilen, nokta bulutlarından doğrudan öğrenebilen ilk derin öğrenme mimarisidir. Temel özellikleri:

- **Permutation Invariance**: Nokta sırasına bağımlı değildir
- **Spatial Transformer Networks (T-Net)**: Giriş dönüşümü öğrenir
- **Global Feature Learning**: Max pooling ile küresel özellik çıkarımı
- **Lightweight Architecture**: Hızlı eğitim ve çıkarım

### 3.2 Multi-Task Learning

Tek bir encoder ağı iki farklı görev için kullanılır:
- Paylaşılan temsil öğrenmesi (shared representation)
- Görev-spesifik başlıklar (task-specific heads)
- Ağırlıklı loss kombinasyonu

### 3.3 Loss Fonksiyonu

```
total_loss = object_loss + defect_weight * defect_loss + λ * feature_transform_regularizer
```

## 4. Sentetik Veri Seti

### 4.1 Veri Üretimi

- **Toplam Örnek**: Eğitim (12000) + Doğrulama (4000) + Test (3000)
- **Nokta Sayısı**: Her örnek için 1024 nokta
- **Normalizasyon**: Merkeze taşıma + birim küre içine ölçekleme
- **Tekrarlanabilirlik**: Sabit seed ile deterministic üretim

### 4.2 Sınıf Dağılımı

- **Dengeli Dağılım**: Her sınıf eşit sayıda örnek
- **Kusur Oranı**: %50 normal, %50 kusurlu
- **Defect Türleri**: Dengeli dağıtım (her tür ~10%)

### 4.3 Augmentation (Sadece Eğitim Seti)

- Küçük rastgele döndürme (Z ekseni etrafında)
- Hafif jitter (std: 0.006, clip: 0.02)
- Kusur sinyalini boğmayacak şekilde kontrollü

## 5. Nesne Sınıfları (10 Sınıf)

| ID | Sınıf Adı | Açıklama | Karakteristik |
|----|-----------|----------|---------------|
| 0 | BoxPart | Kutu şeklinde parça | 6 yüzey, dikdörtgen |
| 1 | CylinderPart | Silindir şeklinde parça | Dairesel yüzey, iki taban |
| 2 | ConePart | Koni şeklinde parça | Konik yüzey, tek taban |
| 3 | GearDisk | Dişli disk | Dişli profil, ince disk |
| 4 | BracketPart | L şeklinde braket | İki dik kol, kompleks geometri |
| 5 | PipePart | İçi boş boru | Silindirik, iç-dış yüzey |
| 6 | RingPart | Halka/ring | Dairesel, ince profil |
| 7 | TJointPart | T bağlantı | T profili, üç kol |
| 8 | LProfilePart | L profil | L şekli, iki dik kol |
| 9 | WheelLikePart | Tekerlek benzeri | Disk + merkez boşluğu |

## 6. Kusur Türleri (10 Tür)

| Tip | Açıklama | Parametreler | Şiddet Aralığı |
|-----|----------|--------------|----------------|
| missing_part | Rastgele bir bölgeden nokta eksikliği | missing_ratio: 0.25 | Orta |
| deformation | Geometrik bükülme/eğilme | severity: 0.35 | Orta |
| local_noise | Yerel gürültü eklenmesi | noise_std: 0.10, affected_ratio: 0.35 | Hafif-Orta |
| scale_distortion | Asimetrik ölçek bozulması | distortion_range: (0.55, 1.55) | Orta |
| surface_bump | Yüzeyde çıkıntı | bump_height: 0.15, bump_ratio: 0.20 | Hafif-Orta |
| surface_dent | Yüzeyde çukur | dent_depth: 0.12, dent_ratio: 0.15 | Hafif |
| hole_defect | Nesne yüzeyinde delik | hole_ratio: 0.30 | Orta |
| edge_damage | Kenar hasarı | damage_ratio: 0.25 | Hafif-Orta |
| warped_axis | Eksen bozulması | warp_severity: 0.40 | Orta |
| partial_collapse | Kısmi çöküş | collapse_ratio: 0.35 | Orta |

## 7. Model Mimarisi: PointNet Multi-Task

### 7.1 Encoder Yapısı

Encoder, PointNet mimarisini takip eder:
- T-Net ile 3x3 giriş dönüşümü
- Conv1d katmanları ile feature extraction
- Feature T-Net ile 64x64 dönüşüm
- Max pooling ile global feature learning

### 7.2 Task-Specific Heads

**Object Classification Head**: 1024 → 512 → 256 → 10
**Defect Classification Head**: 1024 → 512 → 256 → 2

### 7.3 Model Özellikleri

- **Toplam Parametre**: ~3.5M
- **Dropout Oranı**: 0.4 (overfitting önleme)
- **Batch Normalization**: Eğitim stabilitesi
- **T-Net Initialization**: Identity transformdan başlama

## 8. Kurulum

### 8.1 Sistem Gereksinimleri

- Windows 10/11
- Python 3.11+
- PyTorch 2.0+ (CUDA destekli)
- NVIDIA GPU (CUDA Compute Capability 7.0+)
- RAM: 8GB+

### 8.2 Kurulum Adımları

1. Depoyu klonlayın veya indirin:
```bash
cd C:\Users\senax\CascadeProjects
```

2. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

### 8.3 requirements.txt

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
open3d>=0.17.0
tqdm>=4.65.0
```

## 9. Eğitim Komutu

Tam eğitim için aşağıdaki komutu çalıştırın:

```bash
python src/train.py --epochs 60 --batch-size 32 --lr 0.0003 --weight-decay 0.0001 --defect-weight 1.5 --dropout 0.4 --patience 12 --num-train 12000 --num-val 4000
```

### Eğitim Parametreleri

| Parametre | Varsayılan | Açıklama |
|-----------|-----------|----------|
| `--epochs` | 60 | Toplam epoch sayısı |
| `--batch-size` | 32 | Batch boyutu |
| `--lr` | 0.0003 | Öğrenme oranı |
| `--weight-decay` | 0.0001 | L2 düzenlileştirmesi |
| `--defect-weight` | 1.5 | Kusur loss ağırlığı |
| `--dropout` | 0.4 | Dropout oranı |
| `--patience` | 12 | Early stopping patience |
| `--grad-clip` | 1.0 | Gradient clipping max norm |
| `--num-train` | 12000 | Eğitim örnek sayısı |
| `--num-val` | 4000 | Doğrulama örnek sayısı |
| `--num-test` | 3000 | Test örnek sayısı |
| `--num-points` | 1024 | Nokta sayısı |
| `--seed` | 42 | Rastgele tohum |

### Eğitim Çıktıları

Eğitim tamamlandığında aşağıdaki dosyalar oluşturulur:

**Checkpointler:**
- `outputs/checkpoints/best_model.pth` - En iyi doğrulama kusur doğruluğu
- `outputs/checkpoints/last_model.pth` - Son epoch modeli
- `outputs/checkpoints/checkpoint_epoch_X.pth` - Her 5 epochta bir

**Grafikler:**
- `outputs/figures/loss_curve.png` - Loss eğrileri
- `outputs/figures/object_accuracy_curve.png` - Nesne doğruluk
- `outputs/figures/defect_accuracy_curve.png` - Kusur doğruluk
- `outputs/figures/validation_summary.png` - Doğrulama özeti
- `outputs/figures/object_confusion_matrix.png` - Nesne CM
- `outputs/figures/defect_confusion_matrix.png` - Kusur CM

**Loglar:**
- `outputs/logs/training_history.csv` - Tüm metrikler

## 10. Değerlendirme Komutu

Eğitilmiş modeli değerlendirmek için:

```bash
python src/evaluate.py --checkpoint outputs/checkpoints/best_model.pth
```

### Değerlendirme Çıktıları

**Metrikleri:**
- Nesne sınıflandırma doğruluğu
- Kusur sınıflandırma doğruluğu
- Birleşik doğruluk

**Görseller:**
- `outputs/figures/object_confusion_matrix.png`
- `outputs/figures/defect_confusion_matrix.png`

**Raporlar:**
- Precision, Recall, F1-Score
- `outputs/logs/misclassified_examples.txt`

## 11. Demo Komutu

### 11.1 Temel Demo

Projenin özelliklerini görmek için:

```bash
python src/main.py --mode demo
```

### 11.2 Model Tahminleri ile Demo

Eğitilmiş model ile tahminler görmek için:

```bash
python src/visualize.py --mode demo --checkpoint outputs/checkpoints/best_model.pth --num-examples 5
```

### 11.3 İnteraktif Görselleştirme

```bash
python src/visualize.py --mode interactive
```

## 12. Çıktılar

### 12.1 Proje Yapısı

```
.
├── src/
│   ├── synthetic_shapes.py      # 5 geometrik şekil üretimi
│   ├── synthetic_dataset.py     # Veri seti ve augmentation
│   ├── pointnet_model.py        # PointNet multi-task modeli
│   ├── train.py                 # Eğitim scripti
│   ├── evaluate.py              # Değerlendirme scripti
│   ├── visualize.py             # 3D görselleştirme
│   ├── utils.py                 # Yardımcı fonksiyonlar
│   └── main.py                  # Ana kontrol scripti
├── outputs/
│   ├── figures/                 # Grafikler ve görseller
│   ├── checkpoints/             # Model checkpointleri
│   └── logs/                    # Log dosyaları
├── requirements.txt
└── README.md
```

### 12.2 Çıktı Dosyaları

**Eğitim Çıktıları:**
- `outputs/logs/training_history.csv` - Epoch başına tüm metrikler
- `outputs/checkpoints/best_model.pth` - En iyi model
- `outputs/checkpoints/last_model.pth` - Son model

**Grafik Çıktıları:**
- `outputs/figures/loss_curve.png` - Eğitim/doğrulama loss
- `outputs/figures/object_accuracy_curve.png` - Nesne doğruluğu
- `outputs/figures/defect_accuracy_curve.png` - Kusur doğruluğu
- `outputs/figures/validation_summary.png` - Doğrulama özeti
- `outputs/figures/object_confusion_matrix.png` - Nesne CM
- `outputs/figures/defect_confusion_matrix.png` - Kusur CM

**Log Dosyaları:**
- `outputs/logs/misclassified_examples.txt` - Yanlış tahmin örnekleri

## 13. Rapor İçin Kullanılacak Görseller

Aşağıdaki görseller final rapora dahil edilebilir:

1. **loss_curve.png** - Eğitim ve doğrulama loss eğrileri
2. **object_accuracy_curve.png** - Nesne sınıflandırma doğruluğu
3. **defect_accuracy_curve.png** - Kusur sınıflandırma doğruluğu
4. **validation_summary.png** - Doğrulama seti özeti
5. **object_confusion_matrix.png** - Nesne sınıflandırma confusion matrix
6. **defect_confusion_matrix.png** - Kusur sınıflandırma confusion matrix

## 14. Sınırlılıklar ve Gelecek Çalışmalar

### 14.1 Mevcut Sınırlılıklar

- **Sentetik Veri**: Gerçek dünya karmaşıklığını tam yansıtmayabilir
- **Sınırlı Sınıf Sayısı**: 5 nesne sınıfı
- **Basit Kusur Tipleri**: Daha karmaşık kusurlar için geliştirme gerekir
- **Sabit Nokta Sayısı**: 1024 nokta (değişken nokta sayısı desteklenmez)

### 14.2 Gelecek Çalışmalar

- Daha fazla nesne sınıfı ekleme
- Gerçek dünya veri setleri ile test etme
- Daha karmaşık kusur tipleri
- Attention mekanizması ekleme
- Real-time inference optimizasyonu
- PointNet++ veya diğer ileri mimariler
- Unsupervised anomaly detection

## Eski Çıktıları Temizleme

Eski eğitim çıktılarını temizlemek için PowerShell'de aşağıdaki komutu çalıştırın:

```powershell
Remove-Item -Recurse -Force outputs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force runs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force checkpoints -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force logs -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force figures -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -File -Filter "*.pyc" | Remove-Item -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force outputs\figures
New-Item -ItemType Directory -Force outputs\checkpoints
New-Item -ItemType Directory -Force outputs\logs
```

---

**Not**: Bu proje derin öğrenme final projesi olarak geliştirilmiştir. Tüm kodlar ve açıklamalar Türkçe olarak hazırlanmıştır.
"# oylesineprojeler" 
