import cv2
import numpy as np

# Yüzü algılamak için hazır model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_skin_type(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Yüzü bul
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return "Yüz algılanamadı"

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]
        # Yüzün ortasından cilt tonu analizi için örnek al
        center_patch = face[h//4:h//4*3, w//4:w//4*3]

        # Parlaklık (V kanalını analiz et)
        hsv = cv2.cvtColor(center_patch, cv2.COLOR_BGR2HSV)
        v = hsv[:,:,2]
        brightness = np.mean(v)

        # Renk homojenliği (standart sapma ne kadar yüksek?)
        std_dev = np.std(v)

        # Basit karar ağacı
        if brightness > 180 and std_dev < 20:
            return "Yağlı cilt"
        elif brightness < 110 and std_dev > 30:
            return "Kuru cilt"
        elif 120 < brightness < 170 and std_dev < 25:
            return "Normal cilt"
        else:
            return "Karma veya hassas cilt"

    return "Tespit edilemedi"

# Örnek kullanım
print(detect_skin_type(r"C:\Users\ULKU\Desktop\Foto\IMG-20250601-WA0075.jpg"))