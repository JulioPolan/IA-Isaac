import time
import cv2
import numpy as np
from mss import mss
from pynput.keyboard import Controller, Key

# Inicializamos el controlador del teclado
keyboard = Controller()

# Definimos la región de captura (Ajusta x, y, width, height según tu pantalla/juego)
# Para pruebas iniciales, puedes dejar una ventana fija de 800x600 en la esquina superior izquierda
monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

print("Iniciando prueba en 3 segundos... Cambia a la ventana de Isaac.")
time.sleep(3)

with mss() as sfx:
    # 1. Probar captura de pantalla
    screenshot = sfx.grab(monitor)
    img = np.array(screenshot)

    # Convertimos a escala de grises y redimensionamos a 84x84 (Formato estándar para la IA)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    resized_img = cv2.resize(gray_img, (84, 84), interpolation=cv2.INTER_AREA)

    # Guardamos la captura procesada para verificar lo que ve la IA
    cv2.imwrite("vision_ia.png", resized_img)
    print("Captura procesada y guardada como 'vision_ia.png'.")

    # 2. Probar entrada de teclado (Disparar a la derecha por 1 segundo)
    print("Simulando disparo a la derecha (Flecha Derecha)...")
    keyboard.press(Key.right)
    time.sleep(1.0)
    keyboard.release(Key.right)
    print("Prueba completada.")