#!/usr/bin/env python3
"""
Тест захвата камеры через PIL (без OpenCV).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from PIL import ImageGrab
import cv2
import numpy as np

# Способ 1: ImageGrab (только Windows)
try:
    img = ImageGrab.grab()
    print(f"✅ ImageGrab сработал: {img.size}")
except Exception as e:
    print(f"❌ ImageGrab: {e}")

# Способ 2: OpenCV с разными бэкендами
import cv2

backends = [
    (cv2.CAP_DSHOW, "DirectShow"),
    (cv2.CAP_MSMF, "MSMF"),
    (cv2.CAP_ANY, "ANY"),
]

for backend, name in backends:
    try:
        cap = cv2.VideoCapture(0, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        ret, frame = cap.read()
        
        if ret and frame is not None:
            print(f"✅ OpenCV {name} сработал!")
            cap.release()
            break
        else:
            cap.release()
            print(f"❌ OpenCV {name} failed")
    except Exception as e:
        print(f"❌ OpenCV {name} error: {e}")

# Способ 3: Проверка доступных устройств
print("\n📋 Доступные устройства захвата:")
for i in range(5):
    try:
        cap = cv2.VideoCapture(i)
        ret, frame = cap.read()
        if ret:
            print(f"  ✅ Камера {i} доступна")
        else:
            print(f"  ❌ Камера {i} недоступна")
        cap.release()
    except Exception as e:
        print(f"  ❌ Камера {i} error: {e}")
