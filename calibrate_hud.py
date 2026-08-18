import cv2
import numpy as np
from mss import mss

sfx = mss()

# Recuadro ajustado para abarcar los contadores del HUD (debajo de la vida)
hud_crop = {"top": 180, "left": 75, "width": 150, "height": 120}

screenshot = sfx.grab(hud_crop)
img = np.array(screenshot)
bgr_img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

cv2.imwrite("hud_crop_debug.png", bgr_img)
print("Captura del HUD guardada como 'hud_crop_debug.png'.")