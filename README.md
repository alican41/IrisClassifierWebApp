# 🌸 Iris Classifier Web Uygulaması

[![FastAPI](https://img.shields.io/badge/FastAPI-0.104.1-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

PyTorch ile eğitilmiş bir Iris çiçek sınıflandırma modeli için FastAPI tabanlı modern web uygulaması. Machine learning modeli ile gerçek zamanlı tahminler yapabilirsiniz.

## 📋 Özellikler

- ✨ Modern gradient tasarımı ve responsive kullanıcı arayüzü
- 🚀 Hızlı ve güvenilir FastAPI backend
- 📊 Gerçek zamanlı sınıflandırma (Setosa, Versicolor, Virginica)
- 📈 Detaylı olasılık gösterimi ve görselleştirme
- 🎯 Tamamen Türkçe arayüz
- 🎨 Modern CSS animations ve UX tasarımı
- 📱 Mobil uyumlu responsive design

## 📁 Proje Yapısı

```
IrisClassifierWebApp/
├── app.py                 # FastAPI uygulaması
├── model.py              # PyTorch model tanımı
├── iris_model.pth        # Eğitilmiş model (sizin dosyanız)
├── requirements.txt      # Gerekli Python paketleri
├── main.py              # Training kodu (opsiyonel)
└── static/
    └── index.html       # Web arayüzü
```

## 🚀 Kurulum ve Çalıştırma

### Sistem Gereksinimleri

- Python 3.10+
- pip veya conda
- Modern bir web tarayıcısı (Chrome, Firefox, Safari, Edge)

### 1. Depoyu Klonlayın

```bash
git clone https://github.com/alican41/IrisClassifierWebApp.git
cd IrisClassifierWebApp
```

### 2. Virtual Environment Oluşturun (Opsiyonel ama Önerilen)

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Gerekli Paketleri Yükleyin

```bash
pip install -r requirements.txt
```

### 4. Eğitilmiş Model Dosyasını Ekleyin

Eğitilmiş modelinizin state dict dosyasını (`iris_model.pth`) proje köküne kopyalayın.

```bash
# Dosya yapısı:
# IrisClassifierWebApp/
# ├── iris_model.pth  ← Bu dosyayı ekleyin
# ├── app.py
# ├── model.py
# └── static/
```

### 5. Uygulamayı Çalıştırın

```bash
python app.py
```

Sunucu başarıyla başladığında şu mesajı göreceksiniz:

```
INFO:     Uvicorn running on http://127.0.0.1:9999 (Press CTRL+C to quit)
```

### 6. Tarayıcıda Açın

```
http://127.0.0.1:9999
```

## 🖥️ Kullanım

1. **Çiçek özelliklerini girin:** Dört özelliği (sepal uzunluğu, sepal genişliği, petal uzunluğu, petal genişliği) santimetre cinsinden girin
2. **Sınıflandır butonuna tıklayın:** Model otomatik olarak tahmin yapacaktır
3. **Sonuçları görüntüleyin:** Tahmin edilen çiçek türü ve olasılıkları görüntülenecektir

### Örnek Tahminler

**Setosa Çiçeği:**
- Sepal Uzunluğu: 5.1 cm
- Sepal Genişliği: 3.5 cm
- Petal Uzunluğu: 1.4 cm
- Petal Genişliği: 0.2 cm

**Versicolor Çiçeği:**
- Sepal Uzunluğu: 5.9 cm
- Sepal Genişliği: 3.0 cm
- Petal Uzunluğu: 4.2 cm
- Petal Genişliği: 1.5 cm

**Virginica Çiçeği:**
- Sepal Uzunluğu: 6.3 cm
- Sepal Genişliği: 3.3 cm
- Petal Uzunluğu: 6.0 cm
- Petal Genişliği: 2.5 cm

## � Proje Yapısı

```
IrisClassifierWebApp/
├── app.py                      # FastAPI uygulaması - Backend
├── model.py                    # PyTorch model tanımı
├── train.py                    # Model eğitim scripti (referans)
├── iris_model.pth              # Eğitilmiş model (state dict)
├── requirements.txt            # Python bağımlılıkları
├── .gitignore                  # Git ignore dosyası
├── README.md                   # Bu dosya
├── venv/                       # Virtual environment
└── static/
    └── index.html              # Web arayüzü (HTML/CSS/JavaScript)
```

## 🤖 Model Mimarisi

### PyTorch Model Tasarımı

```python
class IrisClassifier(nn.Module):
    - Input Layer: 4 (çiçek özellikleri)
    - Hidden Layer 1: 16 neurons + ReLU activation
    - Hidden Layer 2: 16 neurons + ReLU activation
    - Output Layer: 3 (sınıf tahmini)
```

### Model Bilgileri

**Giriş Özellikleri:**
- Sepal Uzunluğu (cm): 4.0 - 8.0
- Sepal Genişliği (cm): 2.0 - 4.5
- Petal Uzunluğu (cm): 1.0 - 7.0
- Petal Genişliği (cm): 0.1 - 2.5

**Çıkış Sınıfları:**
- 🌺 **Setosa** - Ufak çiçekler, dar petallar
- 🌷 **Versicolor** - Orta büyüklükte çiçekler
- 🌹 **Virginica** - Büyük çiçekler, geniş petallar

**Eğitim Parametreleri:**
- Optimizer: Adam (lr=0.01)
- Loss Function: CrossEntropyLoss
- Epochs: 200
- Test Accuracy: ~97%

## � REST API Endpoints

### GET `/`
Ana sayfa HTML'ini döndürür.

```bash
curl http://127.0.0.1:9999/
```

### POST `/predict`
Iris çiçek türünü tahmin eder.

**İstek:**
```bash
curl -X POST "http://127.0.0.1:9999/predict" \
  -H "Content-Type: application/json" \
  -d "{
    \"sepal_length\": 5.1,
    \"sepal_width\": 3.5,
    \"petal_length\": 1.4,
    \"petal_width\": 0.2
  }"
```

**Başarılı Cevap (200):**
```json
{
  "predicted_class": "Setosa",
  "probabilities": {
    "Setosa": 0.98,
    "Versicolor": 0.015,
    "Virginica": 0.005
  },
  "confidence": 0.98
}
```

### GET `/health`
Sistem sağlık durumunu kontrol eder.

```bash
curl http://127.0.0.1:9999/health
```

**Cevap:**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## � Teknoloji Stack

| Teknoloji | Versiyon | Amaç |
|-----------|---------|------|
| **FastAPI** | 0.104.1 | Web Framework (Backend) |
| **Uvicorn** | 0.24.0 | ASGI Server |
| **PyTorch** | 2.1.0 | Deep Learning Framework |
| **Pydantic** | 2.5.0 | Veri Doğrulaması |
| **HTML5** | - | Frontend Yapısı |
| **CSS3** | - | Styling & Animations |
| **JavaScript** | ES6+ | Interactivity |

## 🖥️ Tarayıcı Uyumluluğu

| Tarayıcı | Durum | Minimum Versiyon |
|----------|-------|------------------|
| Chrome | ✅ Desteklenmiştir | 90+ |
| Firefox | ✅ Desteklenmiştir | 88+ |
| Safari | ✅ Desteklenmiştir | 14+ |
| Edge | ✅ Desteklenmiştir | 90+ |
| Opera | ✅ Desteklenmiştir | 76+ |

## 🐛 Sorun Giderme

### Port kullanımda hatası

Eğer port 9999 kullanımda ise başka bir port seçebilirsiniz:

```bash
# app.py dosyasında port numarasını değiştirin
# uvicorn.run(app, host="127.0.0.1", port=7000)
```

### Model dosyası bulunamıyor

```
FileNotFoundError: [Errno 2] No such file or directory: 'iris_model.pth'
```

Çözüm: `iris_model.pth` dosyasının proje köküne (app.py ile aynı dizinde) olduğundan emin olun.

### Paket yükleme sorunu

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Uvicorn başlama sorunu

```bash
# Verbose mode ile çalıştırın
uvicorn app:app --host 127.0.0.1 --port 9999 --log-level debug
```

## 🎓 Modeli Yeniden Eğit

`train.py` scriptini çalıştırarak modeli yeniden eğitebilirsiniz:

```bash
pip install scikit-learn torchmetrics
python train.py
```

Bu komut yeni bir `iris_model.pth` dosyası oluşturacaktır.

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Lütfen şu adımları izleyin:

1. Bu depoyu fork edin
2. Bir feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'ınıza push edin (`git push origin feature/AmazingFeature`)
5. Bir Pull Request açın

## 📝 Lisans

Bu proje MIT Lisansı altında yayınlanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakın.

## 📧 İletişim

- **GitHub:** [@alican41](https://github.com/alican41)
- **Issues:** [GitHub Issues](https://github.com/alican41/IrisClassifierWebApp/issues)

## 🙏 Teşekkürler

- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Iris Dataset](https://archive.ics.uci.edu/ml/datasets/iris) - Veri seti

## 📊 İstatistikler

- **Model Doğruluğu:** ~97%
- **Veri Seti:** Iris Flowers (150 örnek, 3 sınıf)
- **Eğitim Zamanı:** ~5 saniye
- **Tahmin Zamanı:** <10ms

---

**Son Güncelleme:** 2026-06-23

**Versiyon:** 1.0.0

⭐ Eğer bu proje size yararlı olduysa, lütfen bir yıldız verin! ⭐
