import os
import time
import threading
from flask import Flask, render_template_string
from flask_socketio import SocketIO, emit
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from isaac_env import IsaacEnv

app = Flask(__name__)
app.config['SECRET_KEY'] = 'isaac_secret_key'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

ai_state = {
    "is_running": False,
    "is_paused": False,
    "mode": "train",
    "thread": None
}

class WebControlCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_count = 0
        self.episode_reward = 0.0
        self.episode_steps = 0

    def _on_step(self) -> bool:
        if not ai_state["is_running"]:
            return False

        while ai_state["is_paused"] and ai_state["is_running"]:
            time.sleep(0.1)

        actions = self.locals.get("actions")
        if actions is not None:
            action_id = int(actions[0])
            socketio.emit('key_press', {'action_id': action_id})

        infos = self.locals.get("infos")
        if infos:
            for info in infos:
                if "event" in info and info["event"]:
                    socketio.emit('log', {'data': f"Evento: {info['event']}"})

        rewards = self.locals.get("rewards")
        dones = self.locals.get("dones")

        if rewards is not None:
            self.episode_reward += rewards[0]
            self.episode_steps += 1

        if dones is not None and dones[0]:
            self.episode_count += 1
            socketio.emit('episode_stats', {
                'episode': self.episode_count,
                'reward': round(float(self.episode_reward), 2),
                'steps': self.episode_steps
            })
            self.episode_reward = 0.0
            self.episode_steps = 0

        return True

def ai_worker_loop(mode):
    global ai_state
    env = IsaacEnv()
    
    socketio.emit('log', {'data': f'Iniciando modo {mode}... Enfoca la ventana del juego.'})
    time.sleep(5)

    if mode == "train":
        socketio.emit('status', {'status': 'Entrenando'})
        if os.path.exists("isaac_ppo_model.zip"):
            socketio.emit('log', {'data': 'Cargando modelo previo...'})
            model = PPO.load("isaac_ppo_model", env=env)
        else:
            socketio.emit('log', {'data': 'Creando nuevo modelo PPO...'})
            model = PPO("CnnPolicy", env, verbose=1, learning_rate=0.0003, batch_size=64)

        callback = WebControlCallback()

        try:
            model.learn(total_timesteps=100000, callback=callback, reset_num_timesteps=False)
            model.save("isaac_ppo_model")
            socketio.emit('log', {'data': '¡Modelo guardado!'})
        except Exception as e:
            socketio.emit('log', {'data': f'Entrenamiento interrumpido: {str(e)}'})
            model.save("isaac_ppo_model_interrumpido")

    elif mode == "test":
        socketio.emit('status', {'status': 'Ejecutando Prueba'})
        model_file = "isaac_ppo_model.zip" if os.path.exists("isaac_ppo_model.zip") else "isaac_ppo_model_interrumpido.zip"
        
        if not os.path.exists(model_file):
            socketio.emit('log', {'data': 'Error: No existe un modelo guardado.'})
            env.close()
            ai_state["is_running"] = False
            socketio.emit('status', {'status': 'Inactivo'})
            return

        model = PPO.load(model_file.replace(".zip", ""), env=env)
        obs, _ = env.reset()

        ep_reward = 0
        ep_steps = 0
        ep_count = 0

        while ai_state["is_running"]:
            while ai_state["is_paused"] and ai_state["is_running"]:
                time.sleep(0.1)

            action, _ = model.predict(obs, deterministic=True)
            action_id = int(action)
            socketio.emit('key_press', {'action_id': action_id})

            obs, reward, terminated, truncated, info = env.step(action)

            if "event" in info and info["event"]:
                socketio.emit('log', {'data': f"Evento: {info['event']}"})

            ep_reward += reward
            ep_steps += 1

            if terminated or truncated:
                ep_count += 1
                socketio.emit('episode_stats', {
                    'episode': ep_count,
                    'reward': round(float(ep_reward), 2),
                    'steps': ep_steps
                })
                ep_reward = 0
                ep_steps = 0
                obs, _ = env.reset()

    env.close()
    ai_state["is_running"] = False
    socketio.emit('status', {'status': 'Inactivo'})
    socketio.emit('log', {'data': '--- IA Detenida ---'})

@app.route('/')
def index():
    if not os.path.exists('index.html'):
        return "Error: No se encontró el archivo index.html.", 404
    with open('index.html', 'r', encoding='utf-8') as f:
        return render_template_string(f.read())

@socketio.on('start_ai')
def handle_start(data):
    global ai_state
    if not ai_state["is_running"]:
        ai_state["is_running"] = True
        ai_state["is_paused"] = False
        ai_state["mode"] = data.get("mode", "train")
        ai_state["thread"] = threading.Thread(
            target=ai_worker_loop, args=(ai_state["mode"],), daemon=True
        )
        ai_state["thread"].start()

@socketio.on('pause_ai')
def handle_pause():
    global ai_state
    if ai_state["is_running"]:
        ai_state["is_paused"] = not ai_state["is_paused"]
        status_text = "Pausado" if ai_state["is_paused"] else ("Entrenando" if ai_state["mode"] == "train" else "Ejecutando Prueba")
        socketio.emit('status', {'status': status_text})

@socketio.on('stop_ai')
def handle_stop():
    global ai_state
    if ai_state["is_running"]:
        ai_state["is_running"] = False

if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)