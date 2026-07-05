import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd

MAX_AMMO = 26.0
MAX_KILLS = 26.0
MAX_HEALTH = 100.0


def record_agent_video(
    model,
    scenario,
    out_path,
    n_episodes=5,
    frame_skip=4,
    resolution=(84, 84),
    record_res=(160, 120),
    upscale=3,
    fps=35,
    obs_include_vars=False,
    n_stack=4,
):
    """Runs `model` deterministically in `scenario` and writes an mp4 to out_path.
    Returns the list of per-episode raw rewards. Mirrors VecFrameStack's actual
    reset behavior (zero-pad, newest frame last) rather than repeat-padding."""
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, scenario))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)

    if obs_include_vars:
        game_vars = list(game.get_available_game_variables())
        for var in (vzd.GameVariable.AMMO2, vzd.GameVariable.KILLCOUNT, vzd.GameVariable.HEALTH):
            if var not in game_vars:
                game_vars.append(var)
        game.set_available_game_variables(game_vars)

    game.init()

    if obs_include_vars:
        game_vars = game.get_available_game_variables()
        ammo_idx = game_vars.index(vzd.GameVariable.AMMO2)
        kill_idx = game_vars.index(vzd.GameVariable.KILLCOUNT)
        health_idx = game_vars.index(vzd.GameVariable.HEALTH)

    n_buttons = game.get_available_buttons_size()
    actions = np.eye(n_buttons, dtype=np.uint8).tolist()

    def preprocess(screen_buffer):
        return cv2.resize(screen_buffer, (resolution[1], resolution[0]), interpolation=cv2.INTER_AREA)

    def get_vector(state):
        ammo = state.game_variables[ammo_idx]
        kills = state.game_variables[kill_idx]
        health = state.game_variables[health_idx]
        return np.array(
            [
                np.clip(ammo / MAX_AMMO, 0.0, 1.0),
                np.clip(kills / MAX_KILLS, 0.0, 1.0),
                np.clip(health / MAX_HEALTH, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    frame_size = (record_res[0] * upscale, record_res[1] * upscale)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, frame_size, isColor=False)

    ep_rewards = []
    for _ in range(n_episodes):
        game.new_episode()
        state = game.get_state()

        # zero-padded reset, newest observation last - matches VecFrameStack.reset()
        image_stack = deque([np.zeros(resolution, dtype=np.uint8)] * (n_stack - 1), maxlen=n_stack)
        image_stack.append(preprocess(state.screen_buffer))
        if obs_include_vars:
            vector_stack = deque([np.zeros(3, dtype=np.float32)] * (n_stack - 1), maxlen=n_stack)
            vector_stack.append(get_vector(state))

        ep_reward = 0.0
        while not game.is_episode_finished():
            if obs_include_vars:
                obs = {
                    "image": np.stack(image_stack, axis=0)[None],
                    "vector": np.concatenate(list(vector_stack))[None],
                }
            else:
                obs = np.stack(image_stack, axis=0)[None]
            action_idx, _ = model.predict(obs, deterministic=True)
            action_idx = int(action_idx[0])

            game.set_action(actions[action_idx])
            for _ in range(frame_skip):
                game.advance_action(1)
                ep_reward += game.get_last_reward()
                if game.get_state() is not None:
                    frame = game.get_state().screen_buffer
                    big = cv2.resize(frame, frame_size, interpolation=cv2.INTER_NEAREST)
                    writer.write(big)
                if game.is_episode_finished():
                    break

            if not game.is_episode_finished():
                state = game.get_state()
                image_stack.append(preprocess(state.screen_buffer))
                if obs_include_vars:
                    vector_stack.append(get_vector(state))

        ep_rewards.append(ep_reward)

    writer.release()
    game.close()
    return ep_rewards
