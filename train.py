import time
from stable_baselines3 import PPO
from isaac_env import IsaacEnv

print("Prepara la ventana de Isaac. El entrenamiento iniciará en 5 segundos...")
time.sleep(5)

env = IsaacEnv()
model = PPO("CnnPolicy", env, verbose=1, learning_rate=0.0003)

print("¡Entrenamiento iniciado! Presiona Ctrl + C para detener y guardar manualmente.")

try:
    # Inicia el ciclo de aprendizaje
    model.learn(total_timesteps=10000)
    model.save("isaac_ppo_model")
    print("Modelo guardado exitosamente.")
except KeyboardInterrupt:
    print("\nEntrenamiento interrumpido manualmente. Guardando el progreso actual...")
    model.save("isaac_ppo_model_interrumpido")
    print("Progreso guardado como 'isaac_ppo_model_interrumpido.zip'")
finally:
    env.close()