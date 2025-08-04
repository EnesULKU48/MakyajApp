# import cv2
# import mediapipe as mp

# # Hazırlık
# mp_face_mesh = mp.solutions.face_mesh
# face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

# # Görüntüyü yükle
# image = cv2.imread("hazir_girdi_bisenet.jpg")
# rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# # Landmark tahmini
# results = face_mesh.process(rgb_image)

# # Noktaları al
# if results.multi_face_landmarks:
#     for face_landmarks in results.multi_face_landmarks:
#         h, w, _ = image.shape
#         for idx, lm in enumerate(face_landmarks.landmark):
#             x, y = int(lm.x * w), int(lm.y * h)
#             cv2.circle(image, (x, y), 1, (0, 255, 0), -1)

# cv2.imshow("Landmarklar", image)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


import cv2
import mediapipe as mp

# Mediapipe yüz mesh'i başlat
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1)

# Görüntüyü yükle
image = cv2.imread("hazir_girdi_bisenet.jpg")  # Buraya kendi görselini koy
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Yüzü işle
results = face_mesh.process(rgb_image)

if results.multi_face_landmarks:
    for face_landmarks in results.multi_face_landmarks:
        h, w, _ = image.shape

        def get_point(idx):
            lm = face_landmarks.landmark[idx]
            return int(lm.x * w), int(lm.y * h)

        # Landmark noktaları
        for idx in range(468):
            x, y = get_point(idx)
            cv2.circle(image, (x, y), 1, (0, 255, 0), -1)

        # 🟡 Sol taraf
        nose_left = get_point(61)
        brow_start_left = get_point(70)
        brow_peak_left = get_point(105)
        brow_end_left = get_point(107)

        # 🔴 Sağ taraf
        nose_right = get_point(291)
        brow_start_right = get_point(300)
        brow_peak_right = get_point(334)
        brow_end_right = get_point(336)

        # Sol taraf çizgileri (A-B-C)
        cv2.line(image, nose_left, brow_start_left, (255, 255, 255), 2)  # A çizgisi
        cv2.line(image, nose_left, brow_peak_left, (255, 200, 0), 2)     # B çizgisi
        cv2.line(image, nose_left, brow_end_left, (255, 0, 200), 2)      # C çizgisi

        # Sağ taraf çizgileri (A-B-C)
        cv2.line(image, nose_right, brow_start_right, (255, 255, 255), 2)
        cv2.line(image, nose_right, brow_peak_right, (255, 200, 0), 2)
        cv2.line(image, nose_right, brow_end_right, (255, 0, 200), 2)

        # Orta referans çizgisi (Burun – Çene – Alın)
        alin = get_point(10)
        burun = get_point(1)
        cene = get_point(152)
        cv2.line(image, alin, burun, (0, 255, 255), 1)
        cv2.line(image, burun, cene, (0, 255, 255), 1)

# Sonuç göster
cv2.imshow("Altın Oran Kaş Çizgileri", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
