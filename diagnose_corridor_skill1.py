"""Diagnoses the ~15% failure mode at doom_skill=1 (the actual current training
difficulty) - where do the deaths happen relative to corridor progress?"""

import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH

MODEL_PATH = "checkpoints_corridor_v2/ppo_corridor_v2_1090000_steps.zip"
N_EPISODES = 50
FRAME_SKIP = 4
RESOLUTION = (84, 84)
N_STACK = 4
STARTING_AMMO = 52

model = PPO.load(MODEL_PATH)

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
game.set_window_visible(False)
game.set_screen_format(vzd.ScreenFormat.GRAY8)
game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
game.set_doom_skill(1)  # match current training difficulty, not the hard 5 the periodic video uses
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

    last_progress = 0.0
    last_health = 100.0
    while not game.is_episode_finished():
        obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
        action_idx, _ = model.predict(obs, deterministic=True)
        game.make_action(actions[int(action_idx[0])], FRAME_SKIP)
        if not game.is_episode_finished():
            state = game.get_state()
            img_stack.append(preprocess(state.screen_buffer))
            vec_stack.append(get_vector(state, start_x))
            last_progress = abs(state.game_variables[POSX_I] - start_x) / CORRIDOR_LENGTH
            last_health = state.game_variables[HEALTH_I]

    success = not game.is_player_dead()
    kills = state.game_variables[KILL_I] if state is not None else 0
    results.append(dict(ep=ep, success=success, progress=last_progress, health_before_death=last_health, kills=kills))

game.close()

fails = [r for r in results if not r["success"]]
successes = [r for r in results if r["success"]]
print(f"=== SKILL=1 DIAGNOSIS ({N_EPISODES} episodes, model={MODEL_PATH}) ===")
print(f"success rate: {len(successes)}/{N_EPISODES} ({len(successes)/N_EPISODES:.0%})")
if fails:
    fail_progress = np.array([r["progress"] for r in fails])
    fail_health = np.array([r["health_before_death"] for r in fails])
    fail_kills = np.array([r["kills"] for r in fails])
    print(f"\nFAILURES ({len(fails)}):")
    print(f"  progress at death: mean={fail_progress.mean():.1%}  min={fail_progress.min():.1%}  max={fail_progress.max():.1%}")
    print(f"  health just before death: mean={fail_health.mean():.1f}")
    print(f"  kills before death: mean={fail_kills.mean():.2f}")
    print(f"  progress distribution: {sorted(fail_progress.round(2).tolist())}")
if successes:
    succ_kills = np.array([r["kills"] for r in successes])
    print(f"\nSUCCESSES ({len(successes)}): mean_kills={succ_kills.mean():.2f}")
