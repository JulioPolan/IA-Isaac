import time
import cv2
import numpy as np
from mss import mss
from pynput.keyboard import Controller, Key

keyboard = Controller()


monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

print("Iniciando prueba en 3 segundos... Cambia a la ventana de Isaac.")
time.sleep(3)

with mss() as sfx:
    
    screenshot = sfx.grab(monitor)
    img = np.array(screenshot)

    gray_img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    resized_img = cv2.resize(gray_img, (84, 84), interpolation=cv2.INTER_AREA)

    cv2.imwrite("vision_ia.png", resized_img)
    print("Captura procesada y guardada como 'vision_ia.png'.")

    print("Simulando disparo a la derecha (Flecha Derecha)...")
    keyboard.press(Key.right)
    time.sleep(1.0)
    keyboard.release(Key.right)
    print("Prueba completada.")