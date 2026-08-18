import os
import time
from stable_baselines3 import PPO
from isaac_env import IsaacEnv

# Nombres de los archivos de modelo
MODEL_PATH = "isaac_ppo_model.zip"
INTERRUPTED_MODEL_PATH = "isaac_ppo_model_interrumpido.zip"

# Determinar cuál modelo cargar
file_to_load = None
if os.path.exists(MODEL_PATH):
    file_to_load = "isaac_ppo_model"
elif os.path.exists(INTERRUPTED_MODEL_PATH):
    file_to_load = "isaac_ppo_model_interrumpido"

if not file_to_load:
    print("Error: No se encontró ningún archivo .zip. Ejecuta 'python train.py' primero para entrenar al modelo.")
    exit()

env = IsaacEnv()
print(f"Cargando modelo '{file_to_load}' para pruebas...")
model = PPO.load(file_to_load, env=env)

print("Iniciando modo de prueba en 5 segundos. Cambia a la ventana de Isaac...")
time.sleep(5)

obs, _ = env.reset()

try:
    while True:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print("Episodio finalizado. Reiniciando...")
            obs, _ = env.reset()

except KeyboardInterrupt:
    print("\nModo de prueba detenido.")
finally:
    env.close()