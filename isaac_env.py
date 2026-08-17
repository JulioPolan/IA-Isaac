import time
import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from mss import mss
from pynput.keyboard import Controller, Key

class IsaacEnv(gym.Env):
    def __init__(self):
        super(IsaacEnv, self).__init__()

        # Definimos las acciones discretas posibles para la IA:
        # 0: Nada | 1: Mover Arriba | 2: Mover Abajo | 3: Izquierda | 4: Derecha
        # 5: Disparar Arriba | 6: Disparar Abajo | 7: Disparar Izquierda | 8: Disparar Derecha
        self.action_space = spaces.Discrete(9)

        # La entrada para la IA será una imagen en escala de grises de 84x84 pixeles
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8
        )

        self.keyboard = Controller()
        self.sfx = mss()
        # Ajusta esta región para que coincida exactamente con la ventana de Isaac
        self.monitor = {"top": 100, "left": 100, "width": 800, "height": 600}

        # Mapeo de acciones a teclas
        self.key_map = {
            1: 'w', 2: 's', 3: 'a', 4: 'd',
            5: Key.up, 6: Key.down, 7: Key.left, 8: Key.right
        }
        self.current_key = None

    def _get_observation(self):
        # Captura de pantalla y preprocesamiento a 84x84
        screenshot = self.sfx.grab(self.monitor)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=-1)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Reiniciar estado (Liberar teclas presionadas)
        if self.current_key:
            self.keyboard.release(self.current_key)
            self.current_key = None
            
        time.sleep(0.5)
        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        # 1. Liberar la tecla anterior
        if self.current_key:
            self.keyboard.release(self.current_key)
            self.current_key = None

        # 2. Ejecutar la nueva acción
        if action in self.key_map:
            self.current_key = self.key_map[action]
            self.keyboard.press(self.current_key)

        # Esperar un instante para que el juego procese el movimiento
        time.sleep(0.05)
        
        # 3. Obtener la nueva pantalla
        obs = self._get_observation()

        # 4. Asignar recompensa temporal (+0.1 por mantenerse vivo)
        reward = 0.1
        terminated = False  # Cambiará a True cuando detectemos la muerte del personaje
        truncated = False

        return obs, reward, terminated, truncated, {}

    def close(self):
        if self.current_key:
            self.keyboard.release(self.current_key)
        self.sfx.close()