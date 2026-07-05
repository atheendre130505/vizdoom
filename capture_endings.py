"""Captures the FINAL frame of each episode, labeled with the true outcome
(success/death) and final game stats - so we can visually confirm whether the
agent actually reaches the goal, not just infer it from an unlabeled video."""

import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH

MODEL_PATH = "checkpoints_corridor_v2/best_model.zip"
N_EPISODES = 10
SKILL = 2  # current training skill
FRAME_SKIP = 4
RESOLUTION = (84, 84)
N_STACK = 4
OUT_DIR = "frame_check"

os.makedirs(OUT_DIR, exist_ok=True)
model = PPO.load(MODEL_PATH)

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
game.set_window_visible(False)
game.set_screen_format(vzd.ScreenFormat.GRAY8)
game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)  # higher-res for clearer viewing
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


for ep in range(N_EPISODES):
    game.new_episode()
    state = game.get_state()
    start_x = state.game_variables[POSX_I]
    img_stack = deque([np.zeros(RESOLUTION, dtype=np.uint8)] * (N_STACK - 1), maxlen=N_STACK)
    img_stack.append(preprocess(state.screen_buffer))
    vec_stack = deque([np.zeros(3, dtype=np.float32)] * (N_STACK - 1), maxlen=N_STACK)
    vec_stack.append(get_vector(state, start_x))

    last_frame_big = cv2.resize(state.screen_buffer, (320, 240))
    while not game.is_episode_finished():
        obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
        action_idx, _ = model.predict(obs, deterministic=True)
        game.make_action(actions[int(action_idx[0])], FRAME_SKIP)
        if game.get_state() is not None:
            last_frame_big = cv2.resize(game.get_state().screen_buffer, (320, 240))
            state = game.get_state()
            img_stack.append(preprocess(state.screen_buffer))
            vec_stack.append(get_vector(state, start_x))

    success = not game.is_player_dead()
    kills = state.game_variables[KILL_I]
    progress = abs(state.game_variables[POSX_I] - start_x) / CORRIDOR_LENGTH
    tag = "SUCCESS" if success else "DEATH"
    fname = f"{OUT_DIR}/ep{ep}_{tag}_kills{int(kills)}_progress{progress:.0%}.png"
    cv2.imwrite(fname, last_frame_big)
    print(f"ep {ep}: {tag} kills={kills} progress={progress:.0%} -> {fname}")

game.close()
