import torch
import torchvision.transforms as transforms
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from .model import BiSeNet  # model.py içinde tanımlı

# === MODELİ YÜKLE ===
n_classes = 19
net = BiSeNet(n_classes=n_classes)
net.load_state_dict(torch.load("79999_iter.pth", map_location='cpu'))
net.eval()

# === GÖRÜNTÜYÜ YÜKLE ===
image_path = "facee.jpg"
image = Image.open(image_path).convert('RGB').resize((512, 512))
img_cv = cv2.imread(image_path)
img_cv = cv2.resize(img_cv, (512, 512))

# === TENSÖRE ÇEVİR ===
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])
img_tensor = to_tensor(image).unsqueeze(0)

# === SEGMENTASYON (Cilt Bölgesi) ===
with torch.no_grad():
    out = net(img_tensor)[0]
    parsing = out.squeeze(0).cpu().numpy().argmax(0)

skin_mask = np.zeros_like(parsing, dtype=np.uint8)
skin_mask[parsing == 1] = 255  # sadece cilt sınıfı

# Göz, kaş, dudak, gözlük gibi bölgeleri hariç tut
for cls in [2, 3, 4, 5, 12, 13, 16]:
    skin_mask[parsing == cls] = 0

# === MASKE YUMUŞAT (Gaussian Blur) ===
skin_mask_blur = cv2.GaussianBlur(skin_mask, (21, 21), 0)
alpha = skin_mask_blur / 255.0

# === LAB DÖNÜŞÜM + FONDÖTEN ===
lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)
mean_L = np.mean(L[skin_mask > 0]) if np.any(skin_mask > 0) else 128
corrected_L = np.clip(L + (mean_L - L) * 0.4, 0, 255)

# İsteğe bağlı: hafif pembe alt ton (daha canlı görünüm)
A = np.clip(A + (alpha * 5), 0, 255)

# === KANALLARI BİRLEŞTİR VE BGR'YE DÖN ===
blended_L = (alpha * corrected_L + (1 - alpha) * L).astype(np.uint8)
lab_new = cv2.merge([blended_L, A.astype(np.uint8), B])
final = cv2.cvtColor(lab_new, cv2.COLOR_LAB2BGR)

# === GÖSTER ===
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.title("Orijinal")
plt.imshow(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Cilt Maskesi")
plt.imshow(skin_mask_blur, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Fondötenli")
plt.imshow(cv2.cvtColor(final, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.tight_layout()
plt.show()
