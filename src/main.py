import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
import os

# BiSeNet modelini ve yardımcı fonksiyonları yükle
class BiSeNet(torch.nn.Module):
    def __init__(self, n_classes=19):
        super(BiSeNet, self).__init__()
        from model import BiSeNet as BiSeNetModel
        self.model = BiSeNetModel(n_classes=n_classes)
    def forward(self, x):
        return self.model(x)[0]

def download_bisenet_model():
    model_path = "79999_iter.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "BiSeNet model dosyası bulunamadı! Lütfen 79999_iter.pth dosyasını src klasörüne koy."
        )
    return model_path

def get_bisenet():
    model_path = download_bisenet_model()
    from model import BiSeNet as BiSeNetModel
    n_classes = 19
    net = BiSeNetModel(n_classes=n_classes)
    net.load_state_dict(torch.load(model_path, map_location='cpu'))
    net.eval()
    return net

def face_parsing(image_path, output_path="face_parsing_result.png"):
    net = get_bisenet()
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    image_resized = cv2.resize(image, (512, 512))
    with torch.no_grad():
        tensor = to_tensor(image_resized).unsqueeze(0)
        out = net(tensor)[0]
        parsing = out.squeeze(0).cpu().numpy().argmax(0)
    parsing = cv2.resize(parsing.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    # Cilt (skin) maskesi: class 1
    skin_mask = (parsing == 1)
    # Saç maskesi: class 10 (isteğe bağlı)
    # hair_mask = (parsing == 10)
    # Renkli overlay
    overlay = image.copy()
    overlay[skin_mask] = [0, 255, 255]  # Cilt bölgeleri için sarı overlay
    alpha = 0.5
    result = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    # Kullanıcı dostu kutu
    cv2.rectangle(result, (20, 20), (320, 80), (0,0,0), -1)
    cv2.putText(result, "Cilt haritası (BiSeNet)", (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255,255,255), 3)
    cv2.imwrite(output_path, result)
    print(f"Cilt haritası kaydedildi: {output_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Kullanım: python main.py <foto_yolu>")
        sys.exit(1)
    image_path = sys.argv[1]
    face_parsing(image_path, "face_parsing_result.png") 