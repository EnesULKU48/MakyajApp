import importlib

modules = ['cv2', 'dlib', 'imutils', 'numpy']

for module in modules:
    try:
        importlib.import_module(module)
        print(f"✅ {module} yüklü")
    except ImportError:
        print(f"❌ {module} YÜKLÜ DEĞİL - pip install {module}")
