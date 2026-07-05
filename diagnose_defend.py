"""Runs N deterministic eval episodes on the best model and collects per-episode
diagnostics to answer: why isn't the agent reaching 26/26 kills?
Records the first few episodes to video for human review."""

import os
from collections import Counter, deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

MODEL_PATH = "checkpoints_defend_v5/best_model.zip"
N_EPISODES = 100
VIDEO_EPISODES = 5  # record only the first few, 100 would be a gigabyte
VIDEO_PATH = "diagnose_defend_sample.mp4"
FRAME_SKIP = 4
RESOLUTION = (84, 84)
N_STACK = 4
MAX_AMMO, MAX_KILLS, MAX_HEALTH = 26.0, 26.0, 100.0
STARTING_AMMO = 26

model = PPO.load(MODEL_PATH)

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "defend_the_center.cfg"))
game.set_window_visible(False)
game.set_screen_format(vzd.ScreenFormat.GRAY8)
game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
game_vars = list(game.get_available_game_variables())
for var in (vzd.GameVariable.AMMO2, vzd.GameVariable.KILLCOUNT, vzd.GameVariable.HEALTH):
    if var not in game_vars:
        game_vars.append(var)
game.set_available_game_variables(game_vars)
game.init()

gv = game.get_available_game_variables()
AMMO_I, KILL_I, HP_I = gv.index(vzd.GameVariable.AMMO2), gv.index(vzd.GameVariable.KILLCOUNT), gv.index(vzd.GameVariable.HEALTH)

n_buttons = game.get_available_buttons_size()
actions = np.eye(n_buttons, dtype=np.uint8).tolist()
ATTACK_IDX = 2  # [TURN_LEFT, TURN_RIGHT, ATTACK]


def preprocess(buf):
    return cv2.resize(buf, (RESOLUTION[1], RESOLUTION[0]), interpolation=cv2.INTER_AREA)


def get_vector(state):
    v = state.game_variables
    return np.array(
        [np.clip(v[AMMO_I] / MAX_AMMO, 0, 1), np.clip(v[KILL_I] / MAX_KILLS, 0, 1), np.clip(v[HP_I] / MAX_HEALTH, 0, 1)],
        dtype=np.float32,
    )


frame_size = (480, 360)
writer = cv2.VideoWriter(VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), 35, frame_size, isColor=False)

episodes = []
for ep in range(N_EPISODES):
    game.new_episode()
    state = game.get_state()
    img_stack = deque([np.zeros(RESOLUTION, dtype=np.uint8)] * (N_STACK - 1), maxlen=N_STACK)
    img_stack.append(preprocess(state.screen_buffer))
    vec_stack = deque([np.zeros(3, dtype=np.float32)] * (N_STACK - 1), maxlen=N_STACK)
    vec_stack.append(get_vector(state))

    prev_ammo, prev_kills = STARTING_AMMO, 0
    shot_steps, miss_steps, kill_steps = [], [], []
    steps = 0
    record = ep < VIDEO_EPISODES

    while not game.is_episode_finished():
        obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
        action_idx, _ = model.predict(obs, deterministic=True)
        action_idx = int(action_idx[0])

        game.set_action(actions[action_idx])
        for _ in range(FRAME_SKIP):
            game.advance_action(1)
            if record and game.get_state() is not None:
                big = cv2.resize(game.get_state().screen_buffer, frame_size, interpolation=cv2.INTER_NEAREST)
                writer.write(big)
            if game.is_episode_finished():
                break
        steps += 1

        if not game.is_episode_finished():
            state = game.get_state()
            img_stack.append(preprocess(state.screen_buffer))
            vec_stack.append(get_vector(state))
            ammo, kills = state.game_variables[AMMO_I], state.game_variables[KILL_I]
            used = int(prev_ammo - ammo)
            gained = int(kills - prev_kills)
            if used > 0:
                shot_steps.extend([steps] * used)
                wasted_now = max(used - gained, 0)
                if wasted_now > 0:
                    miss_steps.extend([steps] * wasted_now)
            if gained > 0:
                kill_steps.extend([steps] * gained)
            prev_ammo, prev_kills = ammo, kills

    # final tallies (post-episode state vars are unavailable; use last tracked)
    kills = int(prev_kills)
    end_ammo = int(prev_ammo)
    ammo_used = STARTING_AMMO - end_ammo
    wasted = ammo_used - kills
    died = game.is_player_dead()
    if died:
        cause = "died"
    elif end_ammo == 0:
        cause = "timeout_no_ammo"
    else:
        cause = "timeout_with_ammo"

    episodes.append(dict(ep=ep, kills=kills, ammo_used=ammo_used, wasted=wasted, end_ammo=end_ammo,
                         steps=steps, cause=cause, miss_steps=miss_steps))

writer.release()
game.close()

kills_arr = np.array([e["kills"] for e in episodes])
wasted_arr = np.array([e["wasted"] for e in episodes])
endammo_arr = np.array([e["end_ammo"] for e in episodes])
steps_arr = np.array([e["steps"] for e in episodes])
causes = Counter(e["cause"] for e in episodes)

print(f"=== DIAGNOSIS over {N_EPISODES} episodes (model: {MODEL_PATH}) ===")
print(f"kills:      mean={kills_arr.mean():.2f}  min={kills_arr.min()}  max={kills_arr.max()}  "
      f"26/26 achieved in {(kills_arr == 26).sum()} episodes")
print(f"kill distribution: {dict(sorted(Counter(kills_arr.tolist()).items()))}")
print(f"wasted shots: mean={wasted_arr.mean():.2f}  min={wasted_arr.min()}  max={wasted_arr.max()}  "
      f"episodes with 0 waste: {(wasted_arr == 0).sum()}")
print(f"ammo left at end: mean={endammo_arr.mean():.2f}  episodes ending with ammo left: {(endammo_arr > 0).sum()}")
print(f"episode length (steps of 4 tics): mean={steps_arr.mean():.1f}  max possible ~525")
print(f"end causes: {dict(causes)}")

# where do misses happen - early, mid, late?
all_miss_fracs = []
for e in episodes:
    if e["steps"] > 0:
        all_miss_fracs.extend([s / e["steps"] for s in e["miss_steps"]])
if all_miss_fracs:
    fracs = np.array(all_miss_fracs)
    print(f"miss timing (fraction of episode): early(<33%)={np.mean(fracs < 0.33):.0%}  "
          f"mid={np.mean((fracs >= 0.33) & (fracs < 0.66)):.0%}  late(>66%)={np.mean(fracs >= 0.66):.0%}")

# theoretical: to get 26 kills you need all 26 bullets to kill AND survive to fire them all
perfect_possible = ((endammo_arr == 0) & (wasted_arr == 0)).sum()
print(f"\nepisodes that used ALL ammo with ZERO waste (the only path to 26): {perfect_possible}")
print(f"video of first {VIDEO_EPISODES} episodes: {VIDEO_PATH}")
