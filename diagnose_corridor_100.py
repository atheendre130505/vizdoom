"""100-episode deterministic diagnosis at the CURRENT training skill - death rate
and kill count, matching what the user asked for directly (not the noisy
stochastic training-time numbers)."""

import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH

MODEL_PATH = "checkpoints_corridor_v2/best_model.zip"
N_EPISODES = 100
SKILL = 2
FRAME_SKIP = 4
RESOLUTION = (84, 84)
N_STACK = 4

model = PPO.load(MODEL_PATH)

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
game.set_window_visible(False)
game.set_screen_format(vzd.ScreenFormat.GRAY8)
game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
game.set_doom_skill(SKILL)
game.set_available_buttons(BUTTON_ORDER)
game.set_available_game_variables(
    [vzd.GameVariable.HEALTH, vzd.GameVariable.AMMO2, vzd.GameVariable.POSITION_X, vzd.GameVariable.KILLCOUNT]
)
game.init()
HEALTH_I, AMMO_I, POSX_I, KILL_I = 0, 1, 2, 3

actions = np.eye(len(BUTTON_ORDER), dtype=np.uint8).tolist()


def preprocess(buf):
    return cv2.resize(buf, (RESOLUTION[1], RESOLUTION[0]), interpolation=cv2.INTER_AREA)


def get_vector(state, start_x):
    v = state.game_variables
    progress = abs(v[POSX_I] - start_x) / CORRIDOR_LENGTH
    return np.array(
        [np.clip(v[HEALTH_I] / MAX_HEALTH, 0, 1), np.clip(v[AMMO_I] / MAX_AMMO, 0, 1), np.clip(progress, 0, 1)],
        dtype=np.float32,
    )


results = []
for ep in range(N_EPISODES):
    game.new_episode()
    state = game.get_state()
    start_x = state.game_variables[POSX_I]
    img_stack = deque([np.zeros(RESOLUTION, dtype=np.uint8)] * (N_STACK - 1), maxlen=N_STACK)
    img_stack.append(preprocess(state.screen_buffer))
    vec_stack = deque([np.zeros(3, dtype=np.float32)] * (N_STACK - 1), maxlen=N_STACK)
    vec_stack.append(get_vector(state, start_x))

    while not game.is_episode_finished():
        obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
        action_idx, _ = model.predict(obs, deterministic=True)
        game.make_action(actions[int(action_idx[0])], FRAME_SKIP)
        if not game.is_episode_finished():
            state = game.get_state()
            img_stack.append(preprocess(state.screen_buffer))
            vec_stack.append(get_vector(state, start_x))

    success = not game.is_player_dead()
    kills = state.game_variables[KILL_I]
    results.append(dict(success=success, kills=kills))

game.close()

successes = sum(r["success"] for r in results)
deaths = N_EPISODES - successes
kills = np.array([r["kills"] for r in results])
print(f"=== 100-EPISODE DIAGNOSIS (skill={SKILL}, deterministic, model={MODEL_PATH}) ===")
print(f"reached goal (success): {successes}/{N_EPISODES} ({successes}%)")
print(f"died: {deaths}/{N_EPISODES} ({deaths}%)")
print(f"kills: mean={kills.mean():.2f}  total={int(kills.sum())}  max={int(kills.max())}")
