import gymnasium as gym
from gymnasium import spaces
import numpy as np
import cv2
import mss
import pydirectinput
import time
import os

pydirectinput.PAUSE = 0.0

class IsaacEnv(gym.Env):
    metadata = {'render_modes': ['human']}

    def __init__(self):
        super(IsaacEnv, self).__init__()

        self.action_space = spaces.Discrete(11)
        self.observation_space = spaces.Box(
            low=0, high=255, shape=(84, 84, 1), dtype=np.uint8
        )

        self.sct = mss.mss()
        self.monitor = {"top": 100, "left": 100, "width": 800, "height": 600}
        
        self.previous_frame = None
        self.previous_health_pixels = 0
        self.room_timer = 0
        
        self.damage_cooldown = 0 

        self.dataset_dir = os.path.join(os.getcwd(), "dataset_salas")
        if not os.path.exists(self.dataset_dir):
            os.makedirs(self.dataset_dir)
        self.img_counter = 0

    def _get_full_frame(self):
        sct_img = self.sct.grab(self.monitor)
        return np.array(sct_img)

    def _get_screen(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=-1)

    def _get_health_level(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
        hearts_roi = hsv[10:70, 10:180]
        
        lower_red1 = np.array([0, 100, 100])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([160, 100, 100])
        upper_red2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hearts_roi, lower_red1, upper_red1)
        mask2 = cv2.inRange(hearts_roi, lower_red2, upper_red2)
        red_mask = mask1 + mask2
        
        return cv2.countNonZero(red_mask)

    def _is_game_over(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        return np.mean(gray) < 8

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        full_frame = self._get_full_frame()
        self.previous_frame = self._get_screen(full_frame)
        self.previous_health_pixels = self._get_health_level(full_frame)
        self.room_timer = 0
        self.damage_cooldown = 0
        return self.previous_frame, {}

    def step(self, action):
        key_to_press = None
        if action == 1: key_to_press = 'w'
        elif action == 2: key_to_press = 's'
        elif action == 3: key_to_press = 'a'
        elif action == 4: key_to_press = 'd'
        elif action == 5: key_to_press = 'up'
        elif action == 6: key_to_press = 'down'
        elif action == 7: key_to_press = 'left'
        elif action == 8: key_to_press = 'right'
        elif action == 9: key_to_press = 'e'
        elif action == 10: key_to_press = 'space'

        if key_to_press:
            pydirectinput.keyDown(key_to_press)
            time.sleep(0.04)
            pydirectinput.keyUp(key_to_press)
        else:
            time.sleep(0.04)

        full_frame = self._get_full_frame()
        current_frame = self._get_screen(full_frame)
        current_health = self._get_health_level(full_frame)

        reward = 0.01
        terminated = False
        event_msg = None

        if self.damage_cooldown > 0:
            self.damage_cooldown -= 1

        if self.damage_cooldown == 0 and current_health < (self.previous_health_pixels - 150):
            reward -= 5.0
            event_msg = "Daño recibido (-5.0)"
            self.damage_cooldown = 25  

        if self._is_game_over(full_frame):
            reward -= 15.0
            terminated = True
            event_msg = "Jugador muerto (-15.0)"

        diff = cv2.absdiff(current_frame, self.previous_frame)
        movement_score = np.sum(diff) / 255.0

        if movement_score > 2500:
            reward += 3.0
            self.room_timer = 0
            event_msg = "Nueva sala (+3.0)"

            self.img_counter += 1
            filename = os.path.join(self.dataset_dir, f"sala_{self.img_counter:04d}.png")
            cv2.imwrite(filename, cv2.cvtColor(full_frame, cv2.COLOR_BGRA2BGR))

        elif movement_score < 100:
            self.room_timer += 1
        else:
            self.room_timer = max(0, self.room_timer - 1)

        if self.room_timer > 300:
            reward -= 0.5
        if self.room_timer > 600:
            reward -= 2.0

        self.previous_frame = current_frame
        if self.damage_cooldown == 0:
            self.previous_health_pixels = current_health

        info = {"event": event_msg} if event_msg else {}
        return current_frame, reward, terminated, False, info

    def close(self):
        cv2.destroyAllWindows()