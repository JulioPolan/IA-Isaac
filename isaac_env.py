import os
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

        # 11 acciones (0=Nada, 1-4=WASD, 5-8=Flechas, 9=Shift/Bomba, 10=Espacio/Objeto)
        self.action_space = spaces.Discrete(11)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8
        )

        self.keyboard = Controller()
        self.sfx = mss()
        
        # Coordenadas de captura
        self.monitor = {"top": 100, "left": 100, "width": 800, "height": 600}
        self.health_crop = {"top": 120, "left": 120, "width": 250, "height": 80}
        self.hud_crop = {"top": 180, "left": 75, "width": 150, "height": 120}
        self.boss_hp_crop = {"top": 620, "left": 300, "width": 400, "height": 50}
        
        # Área del centro de la habitación (donde ocurre el combate activo)
        self.combat_crop = {"top": 250, "left": 250, "width": 500, "height": 350}

        # Cargar plantillas de puertas especiales
        self.treasure_templates = self._load_templates(["treasure_open.png", "treasure_closed.png"])
        self.shop_templates = self._load_templates(["shop_open.png", "shop_closed.png"])
        self.boss_templates = self._load_templates(["boss_open.png", "boss_closed.png"])

        self.key_map = {
            1: 'w', 2: 's', 3: 'a', 4: 'd',
            5: Key.up, 6: Key.down, 7: Key.left, 8: Key.right,
            9: 'e',
            10: Key.space
        }
        self.current_key = None
        self.previous_health = 0
        self.previous_hud_frame = None
        self.previous_frame = None
        self.previous_combat_frame = None
        
        self.treasure_cooldown = 0
        self.shop_cooldown = 0
        self.boss_cooldown = 0
        self.boss_active = False

    def _load_templates(self, file_list):
        templates = []
        for img_name in file_list:
            path = os.path.join("images", img_name)
            if os.path.exists(path):
                tmpl = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if tmpl is not None:
                    templates.append(tmpl)
        return templates

    def _get_observation(self, raw_gray=False):
        screenshot = self.sfx.grab(self.monitor)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        if raw_gray:
            return gray
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=-1)

    def _get_combat_frame(self):
        screenshot = self.sfx.grab(self.combat_crop)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return cv2.resize(gray, (100, 70), interpolation=cv2.INTER_AREA)

    def _match_templates(self, gray_screen, templates, threshold=0.75):
        if not templates:
            return False
        for tmpl in templates:
            res = cv2.matchTemplate(gray_screen, tmpl, cv2.TM_CCOEFF_NORMED)
            if np.max(res) >= threshold:
                return True
        return False

    def _get_health_pixels(self):
        screenshot = self.sfx.grab(self.health_crop)
        img = np.array(screenshot)
        bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        lower_red1, upper_red1 = np.array([0, 100, 100]), np.array([10, 255, 255])
        lower_red2, upper_red2 = np.array([160, 100, 100]), np.array([180, 255, 255])

        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        return cv2.countNonZero(cv2.bitwise_or(mask1, mask2))

    def _get_boss_hp_pixels(self):
        screenshot = self.sfx.grab(self.boss_hp_crop)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
        return cv2.countNonZero(thresh)

    def _get_hud_frame(self):
        screenshot = self.sfx.grab(self.hud_crop)
        img = np.array(screenshot)
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        return cv2.resize(gray, (50, 50), interpolation=cv2.INTER_AREA)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.current_key:
            self.keyboard.release(self.current_key)
            self.current_key = None
            
        time.sleep(0.5)
        self.previous_health = self._get_health_pixels()
        self.previous_hud_frame = self._get_hud_frame()
        self.previous_frame = self._get_observation(raw_gray=True)
        self.previous_combat_frame = self._get_combat_frame()
        
        self.treasure_cooldown = 0
        self.shop_cooldown = 0
        self.boss_cooldown = 0
        self.boss_active = False
        
        obs = self._get_observation()
        return obs, {}

    def step(self, action):
        if isinstance(action, np.ndarray):
            action = int(action.item())
        else:
            action = int(action)

        if self.current_key:
            self.keyboard.release(self.current_key)
            self.current_key = None

        if action in self.key_map:
            self.current_key = self.key_map[action]
            self.keyboard.press(self.current_key)

        time.sleep(0.05)
        
        raw_gray = self._get_observation(raw_gray=True)
        current_combat = self._get_combat_frame()
        obs = np.expand_dims(cv2.resize(raw_gray, (84, 84), interpolation=cv2.INTER_AREA), axis=-1)
        
        current_health = self._get_health_pixels()
        current_hud = self._get_hud_frame()

        reward = 0.0
        terminated = False

        # 1. Movimiento básico y prevención de inactividad
        frame_diff = cv2.absdiff(self.previous_frame, raw_gray)
        movement_score = np.sum(frame_diff) / 255.0

        if movement_score < 50:
            reward -= 0.5
        else:
            reward += 0.05

        # 2. Recompensa por Dañar o Matar Enemigos Comunes
        # Mide la actividad visual rápida en el centro de la habitación
        combat_diff = cv2.absdiff(self.previous_combat_frame, current_combat)
        combat_score = np.sum(combat_diff) / 255.0

        # Si disparó/atacó en este step (acciones 5 a 8 son las flechas)
        is_shooting = action in [5, 6, 7, 8]

        # Si hay cambio en el área de combate, está disparando y NO recibió daño
        if current_health >= self.previous_health and is_shooting:
            if combat_score > 300:  # Muerte/desaparición de enemigo o salpicadura de sangre
                reward += 15.0
            elif combat_score > 100:  # Impacto de lágrima sobre enemigo
                reward += 3.0

        # 3. Curación
        if current_health > (self.previous_health + 15):
            reward += 12.0

        # 4. Detección de Puertas Especiales
        if self.treasure_cooldown > 0:
            self.treasure_cooldown -= 1
        elif self._match_templates(raw_gray, self.treasure_templates):
            reward += 15.0
            self.treasure_cooldown = 40

        if self.shop_cooldown > 0:
            self.shop_cooldown -= 1
        elif self._match_templates(raw_gray, self.shop_templates):
            reward += 10.0
            self.shop_cooldown = 40

        if self.boss_cooldown > 0:
            self.boss_cooldown -= 1
        elif self._match_templates(raw_gray, self.boss_templates):
            reward += 20.0
            self.boss_cooldown = 40

        # 5. Monitoreo del combate con el Jefe (+50.0 por derrotarlo)
        boss_hp_pixels = self._get_boss_hp_pixels()
        if boss_hp_pixels > 200:
            self.boss_active = True
        elif self.boss_active and boss_hp_pixels < 50:
            reward += 50.0
            self.boss_active = False

        # 6. Ítems recopilados en el HUD
        hud_diff = cv2.absdiff(self.previous_hud_frame, current_hud)
        hud_change_score = np.sum(hud_diff) / 255.0

        if hud_change_score > 80 and current_health >= self.previous_health:
            reward += 8.0

        # 7. Penalización por daño y Muerte
        if current_health < (self.previous_health - 30):
            reward = -10.0
            
        if current_health < 20:
            reward = -50.0
            terminated = True

        self.previous_health = current_health
        self.previous_hud_frame = current_hud
        self.previous_frame = raw_gray
        self.previous_combat_frame = current_combat

        return obs, reward, terminated, False, {}

    def close(self):
        if self.current_key:
            self.keyboard.release(self.current_key)
        self.sfx.close()