import cv2
import numpy as np
from mss import mss

sfx = mss()

# Ajusta estas coordenadas para recorta únicamente la zona de los corazones (arriba a la izquierda de Isaac)
health_crop = {"top": 120, "left": 120, "width": 180, "height": 50}

print("Capturando zona de salud...")
screenshot = sfx.grab(health_crop)
img = np.array(screenshot)

# Convertir de BGRA a BGR y luego a HSV para detectar tonos rojos de corazones
bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

# Rangos de color rojo en HSV
lower_red1 = np.array([0, 70, 50])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 70, 50])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(hsv_img, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv_img, lower_red2, upper_red2)
red_mask = cv2.bitwise_or(mask1, mask2)

# Contar píxeles rojos detectados
red_pixels = cv2.countNonZero(red_mask)

cv2.imwrite("health_crop_debug.png", bgr_img)
cv2.imwrite("health_mask_debug.png", red_mask)

print(f"Píxeles rojos detectados: {red_pixels}")
print("Imágenes guardadas: 'health_crop_debug.png' y 'health_mask_debug.png'")