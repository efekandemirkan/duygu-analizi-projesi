## 13. Deneysel Sonuçlar ve Model Karşılaştırması

Proje kapsamında önce temel (baseline) bir CNN modeli eğitilmiş, ardından test ve karışıklık matrisi analizine dayanarak model iyileştirilmiştir.

### 13.1. Baseline vs İyileştirilmiş Model

| Özellik / Metrik | Baseline Model | İyileştirilmiş Model | Değişim |
|---|---:|---:|---:|
| Mimari | 3 bloklu tek `Conv2D` CNN | 4 bloklu çift `Conv2D` CNN (VGG benzeri) | Daha derin yapı |
| Veri Artırma | Yok | Yatay çevirme, döndürme, yakınlaştırma, kaydırma | Eklendi |
| Sınıf Dengesizliği & Kayıp | Standart CE | Karekök yumuşatmalı `class_weight` + `label_smoothing=0.05` | Eklendi |
| **Test Accuracy** | **%59.75** | **%63.69** | **+3.94 puan** |
| **Macro Recall** | %55.36 | **%61.97** | **+6.61 puan** |
| **Macro F1-Score** | 0.5678 | **0.6037** | **+0.0359** |
| **Weighted F1-Score** | 0.5888 | **0.6331** | **+0.0443** |

### 13.2. Sınıf Bazlı Test Performansı (İyileştirilmiş Model — 7.178 Test Görüntüsü)

| Duygu Sınıfı | Precision | Recall | F1-Score | Örnek Sayısı |
|---|---:|---:|---:|---:|
| `angry` (Öfkeli) | 0.5336 | 0.5804 | 0.5560 | 958 |
| `disgust` (Tiksinmiş) | 0.4631 | 0.6216 | 0.5308 | 111 |
| `fear` (Korkmuş) | 0.4922 | 0.3682 | 0.4212 | 1024 |
| `happy` (Mutlu) | 0.8713 | 0.8433 | 0.8571 | 1774 |
| `neutral` (Nötr) | 0.5408 | 0.7088 | 0.6135 | 1233 |
| `sad` (Üzgün) | 0.5508 | 0.4563 | 0.4991 | 1247 |
| `surprise` (Şaşkın) | 0.7380 | 0.7593 | 0.7485 | 831 |

### 13.3. Eğitim, Değerlendirme ve Tahmin Çıktıları

**Eğitim ve Doğrulama Eğrileri:**
![Eğitim Eğrileri](results/training_curves.png)

**Test Seti Karışıklık Matrisi:**
![Karışıklık Matrisi](results/confusion_matrix.png)

**Örnek Tekil Görüntü Tahmini (`predict.py`):**
![Tahmin Çıktısı](results/prediction_output.png)

## 14. Proje Klasör Yapısı ve Kullanım

```text
duygu-analizi-projesi/
├── dataset/                # FER-2013 train/ ve test/ klasörleri (.gitignore ile hariç tutulur)
├── models/                 # Eğitilmiş model (.keras) ve class_names.json
├── results/                # Eğitim grafikleri, karışıklık matrisi, sınıflandırma raporu ve tahmin çıktısı
├── preprocess.py           # Veri yükleme, normalizasyon, veri artırma ve sınıf ağırlıkları
├── model.py                # 4 bloklu çift evrişimli CNN mimarisi
├── train.py                # Model eğitimi, callback'ler ve grafik kaydı
├── evaluate.py             # Test seti metrikleri ve karışıklık matrisi
├── predict.py              # Yeni yüz görüntülerinden duygu tahmini
├── requirements.txt        # Python bağımlılıkları
└── README.md               # Proje dokümantasyonu
```

### Kurulum ve Çalıştırma

```powershell
# 1. Sanal ortamı oluşturup aktif edin
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Bağımlılıkları kurun
pip install -r requirements.txt

# 3. Modeli eğitin
python train.py

# 4. Test seti üzerinde değerlendirin
python evaluate.py

# 5. Yeni bir görüntü üzerinde tahmin yapın
python predict.py "dataset\test\angry\PrivateTest_10131363.jpg"
```

---

**Proje Adı:** FER-2013 Tabanlı Yüz İfadelerinden Duygu Tanıma Sistemi  
**Ana Teknoloji:** Python, TensorFlow / Keras, OpenCV, scikit-learn  
**Model Yaklaşımı:** 4 Bloklu Evrişimsel Sinir Ağı (CNN)  
**Veri Seti:** FER-2013 (`28.709` eğitim/doğrulama, `7.178` test görüntüsü)  
**Test Doğruluğu:** `%63.69` (Baseline: `%59.75`)  
**Durum:** Tamamlandı
