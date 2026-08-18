import os
import time
from stable_baselines3 import PPO
from isaac_env import IsaacEnv

MODEL_PATH = "isaac_ppo_model.zip"
INTERRUPTED_MODEL_PATH = "isaac_ppo_model_interrumpido.zip"

print("Prepara la ventana de Isaac. El entrenamiento iniciará en 5 segundos...")
time.sleep(5)

env = IsaacEnv()

file_to_load = None
if os.path.exists(MODEL_PATH):
    file_to_load = "isaac_ppo_model"
elif os.path.exists(INTERRUPTED_MODEL_PATH):
    file_to_load = "isaac_ppo_model_interrumpido"

if file_to_load:
    print(f"Cargando modelo guardado previo desde '{file_to_load}'...")
    model = PPO.load(file_to_load, env=env)
else:
    print("No se encontró ningún modelo previo. Creando un modelo nuevo...")
    model = PPO(
        "CnnPolicy", 
        env, 
        verbose=1, 
        learning_rate=0.00025,
        n_steps=2048,
        batch_size=64
    )

print("¡Entrenamiento iniciado! Presiona Ctrl + C para detener y guardar manualmente.")

try:
    model.learn(total_timesteps=50000)
    model.save("isaac_ppo_model")
    print("Modelo guardado exitosamente como 'isaac_ppo_model.zip'.")
except KeyboardInterrupt:
    print("\nEntrenamiento interrumpido manualmente. Guardando progreso...")
    model.save("isaac_ppo_model_interrumpido")
    print("Progreso guardado como 'isaac_ppo_model_interrumpido.zip'.")
finally:
    env.close()