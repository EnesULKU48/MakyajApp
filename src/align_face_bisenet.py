import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from bisenet_model import DummyBiSeNet  # Gerçek modelle değiştir

def crop_face_with_bisenet(image_path, model, device):
    image = Image.open(image_path).convert("RGB")
    original = np.array(image)

    tf = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    input_tensor = tf(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(input_tensor)[0]  # (1, 19, 512, 512)
        parsing = out.squeeze(0).argmax(0).cpu().numpy()  # (512, 512)

    # Yüz ID = 1 (değişebilir veri kümesine göre)
    face_mask = (parsing == 1).astype(np.uint8) * 255

    # Bounding box al
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("Yüz maskesi bulunamadı.")
        return None

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # Orijinal görüntüye göre oranla geri ölçekle
    h_ratio = original.shape[0] / 512
    w_ratio = original.shape[1] / 512

    x = int(x * w_ratio)
    y = int(y * h_ratio)
    w = int(w * w_ratio)
    h = int(h * h_ratio)

    cropped = original[y:y+h, x:x+w]
    resized = cv2.resize(cropped, (256, 256))

    return resized

# -------------------------------
# Deneme
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DummyBiSeNet()  # Gerçek modelle değiştir
model.eval()
model.to(device)

result = crop_face_with_bisenet("facee.jpg", model, device)
if result is not None:
    cv2.imshow("Yüz Segmentasyonu ile Kırpılmış", result)
    cv2.imwrite("hazir_girdi_bisenet.jpg", result)
    cv2.waitKey(0)
