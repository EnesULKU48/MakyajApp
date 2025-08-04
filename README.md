# MakyajApp
=======
# Makyaj Analiz Uygulaması

Yüz fotoğraflarında cilt analizi ve altın oran hesaplaması yapan Python uygulaması.

## Özellikler

- Yüz tespiti (MediaPipe kullanarak)
- Cilt analizi (yağlı/kuru bölgeler)
- Altın oran hesaplaması ve görselleştirme
- Sonuçların görsel olarak işaretlenmesi

## Kurulum

1. Python 3.8+ yüklü olmalıdır

2. Virtual environment oluşturun ve aktifleştirin:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
.\venv\Scripts\activate   # Windows
```

3. Gerekli kütüphaneleri yükleyin:
```bash
pip install -r requirements.txt
```

## Kullanım

1. Bir yüz fotoğrafı ile analiz yapın:
```bash
python src/main.py path/to/image.jpg
```

2. Program 3 sonuç dosyası oluşturacak:
- face_detection.jpg: Tespit edilen yüz
- skin_analysis.jpg: Yağlı (kırmızı) ve kuru (mavi) bölgeler
- golden_ratio.jpg: Altın oran çizgileri ve ölçümleri

## Proje Yapısı

```
src/
├── face_detection/
│   ├── __init__.py
│   └── face_detector.py
├── face_analysis/
│   ├── __init__.py
│   ├── skin_analyzer.py
│   └── golden_ratio.py
├── __init__.py
└── main.py
```

## Geliştirme

1. Yeni özellik eklemek için ilgili modülü genişletin
2. Her değişiklik için test ekleyin
3. Kodunuzu test edin
4. Pull request gönderin

## Lisans

MIT 
