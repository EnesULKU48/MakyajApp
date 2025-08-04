import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
from bisenet.model import BiSeNet  # dikkat: import yoluna göre düzenle

# ----------- MODEL YÜKLEME -----------
def load_bisenet(model_path, device):
    n_classes = 19
    net = BiSeNet(n_classes=n_classes)
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.to(device)
    net.eval()
    return net

# ----------- MASKEDEN YÜZ CROP -----------
def crop_face_bisenet(image_path, model, device):
    image = Image.open(image_path).convert("RGB")
    original = np.array(image)

    tf = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    input_tensor = tf(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(input_tensor)[0]
        parsing = out.squeeze(0).argmax(0).cpu().numpy()

    # Sadece cilt değil, yüzün tamamını kapsayacak sınıflar
    face_classes = [1, 2, 3, 4, 5, 10, 11, 14]

    face_mask = np.zeros_like(parsing, dtype=np.uint8)
    for cls in face_classes:
        face_mask[parsing == cls] = 255


    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("Yüz bulunamadı.")
        return None

    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # Ölçek geri dönüş
    h_ratio = original.shape[0] / 512
    w_ratio = original.shape[1] / 512
    x = int(x * w_ratio)
    y = int(y * h_ratio)
    w = int(w * w_ratio)
    h = int(h * h_ratio)

    cropped = original[y:y+h, x:x+w]
    resized = cv2.resize(cropped, (256, 256))

    return resized

# ----------- TEST -----------
if __name__ == "__main__":
    image_path = "face.jpg"
    model_path = "bisenet/79999_iter.pth"  # dosya yolunu ayarla

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_bisenet(model_path, device)

    result = crop_face_bisenet(image_path, model, device)
    if result is not None:
        cv2.imshow("BiSeNet Yüz Crop", result)
        cv2.imwrite("hazir_girdi_bisenet.jpg", result)
        cv2.waitKey(0)
