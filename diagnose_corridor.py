"""Quantifies current corridor agent behavior: kills, ammo used, damage taken,
shots fired - to confirm/deny "it doesn't fight back" before changing the reward."""

import os
from collections import deque

import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH

MODEL_PATH = "checkpoints_corridor/best_model.zip"
N_EPISODES = 30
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
game.set_doom_skill(5)
game.set_available_buttons(BUTTON_ORDER)
game.set_available_game_variables(
    [vzd.GameVariable.HEALTH, vzd.GameVariable.AMMO2, vzd.GameVariable.POSITION_X, vzd.GameVariable.KILLCOUNT]
)
game.init()
HEALTH_I, AMMO_I, POSX_I, KILL_I = 0, 1, 2, 3

import cv2

actions = np.eye(len(BUTTON_ORDER), dtype=np.uint8).tolist()
ATTACK_IDX = BUTTON_ORDER.index(vzd.Button.ATTACK)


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

    attack_actions_taken = 0
    total_actions = 0
    steps = 0
    while not game.is_episode_finished():
        obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
        action_idx, _ = model.predict(obs, deterministic=True)
        action_idx = int(action_idx[0])
        total_actions += 1
        if action_idx == ATTACK_IDX:
            attack_actions_taken += 1

        game.make_action(actions[action_idx], FRAME_SKIP)
        steps += 1
        if not game.is_episode_finished():
            state = game.get_state()
            img_stack.append(preprocess(state.screen_buffer))
            vec_stack.append(get_vector(state, start_x))

    final_health = state.game_variables[HEALTH_I] if not game.is_player_dead() else 0
    final_ammo = state.game_variables[AMMO_I]
    final_kills = state.game_variables[KILL_I]
    ammo_used = STARTING_AMMO - final_ammo
    success = not game.is_player_dead()
    progress = abs(state.game_variables[POSX_I] - start_x) / CORRIDOR_LENGTH

    results.append(dict(
        ep=ep, success=success, kills=final_kills, ammo_used=ammo_used,
        attack_frac=attack_actions_taken / max(total_actions, 1),
        damage_taken=100 - final_health if success else None,
        progress=progress, steps=steps,
    ))

game.close()

kills = np.array([r["kills"] for r in results])
ammo_used = np.array([r["ammo_used"] for r in results])
attack_frac = np.array([r["attack_frac"] for r in results])
progress = np.array([r["progress"] for r in results])
successes = [r for r in results if r["success"]]

print(f"=== CORRIDOR BEHAVIOR DIAGNOSIS ({N_EPISODES} episodes, skill=5, model={MODEL_PATH}) ===")
print(f"success rate: {len(successes)}/{N_EPISODES} ({len(successes)/N_EPISODES:.0%})")
print(f"kills: mean={kills.mean():.2f}  max={kills.max()}  episodes with 0 kills: {(kills == 0).sum()}/{N_EPISODES}")
print(f"ammo used: mean={ammo_used.mean():.2f} / {STARTING_AMMO} starting")
print(f"fraction of actions that were ATTACK: mean={attack_frac.mean():.1%}  "
      f"(1/7 = {1/7:.1%} would be pure chance)")
print(f"progress toward goal: mean={progress.mean():.1%}")
if successes:
    dmg = [r["damage_taken"] for r in successes]
    print(f"damage taken in successful episodes: mean={np.mean(dmg):.1f} HP")
print(f"\nverdict: {'AVOIDS COMBAT' if attack_frac.mean() < 0.1 and kills.mean() < 1 else 'ENGAGES SOME'}")
