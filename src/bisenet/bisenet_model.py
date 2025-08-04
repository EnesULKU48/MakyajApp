# bisenet_model.py
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# BiSeNet yapısını tanımlayan minimal class (Örn: CelebAMask-HQ için)
class DummyBiSeNet(nn.Module):  # Burada gerçek BiSeNet class'ı olmalı
    def __init__(self, n_classes=19):
        super().__init__()
        # Buraya pre-trained BiSeNet yapısı eklenmeli
        pass

    def forward(self, x):
        # Dummy çıkış
        return torch.zeros((1, 19, 512, 512))
