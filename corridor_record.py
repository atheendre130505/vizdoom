import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH


def record_corridor_video(
    model,
    out_path,
    n_episodes=5,
    frame_skip=4,
    resolution=(84, 84),
    record_res=(160, 120),
    upscale=3,
    fps=35,
    n_stack=4,
    doom_skill=5,
    color=False,
):
    """Mirrors CorridorEnv's exact obs/action construction. Runs at doom_skill=5
    (full difficulty) by default regardless of what skill training is currently
    at, so recorded footage always reflects true final-difficulty performance.

    `color=True` records the output video in RGB instead of grayscale - the game
    is queried in RGB24 either way and converted to grayscale in Python for the
    model's input (which must match training's GRAY8 observation), so this only
    changes what gets written to disk, not what the policy sees or decides."""
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24 if color else vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.set_doom_skill(doom_skill)
    game.set_available_buttons(BUTTON_ORDER)
    game.set_available_game_variables(
        [vzd.GameVariable.HEALTH, vzd.GameVariable.AMMO2, vzd.GameVariable.POSITION_X, vzd.GameVariable.KILLCOUNT]
    )
    game.init()
    HEALTH_I, AMMO_I, POSX_I = 0, 1, 2

    actions = np.eye(len(BUTTON_ORDER), dtype=np.uint8).tolist()

    def to_gray(buf):
        return cv2.cvtColor(buf, cv2.COLOR_RGB2GRAY) if color else buf

    def preprocess(buf):
        return cv2.resize(to_gray(buf), (resolution[1], resolution[0]), interpolation=cv2.INTER_AREA)

    def get_vector(state, start_x):
        v = state.game_variables
        progress = abs(v[POSX_I] - start_x) / CORRIDOR_LENGTH
        return np.array(
            [np.clip(v[HEALTH_I] / MAX_HEALTH, 0, 1), np.clip(v[AMMO_I] / MAX_AMMO, 0, 1), np.clip(progress, 0, 1)],
            dtype=np.float32,
        )

    frame_size = (record_res[0] * upscale, record_res[1] * upscale)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size, isColor=color)

    ep_results = []
    for _ in range(n_episodes):
        game.new_episode()
        state = game.get_state()
        start_x = state.game_variables[POSX_I]

        img_stack = deque([np.zeros(resolution, dtype=np.uint8)] * (n_stack - 1), maxlen=n_stack)
        img_stack.append(preprocess(state.screen_buffer))
        vec_stack = deque([np.zeros(3, dtype=np.float32)] * (n_stack - 1), maxlen=n_stack)
        vec_stack.append(get_vector(state, start_x))

        ep_reward = 0.0
        while not game.is_episode_finished():
            obs = {"image": np.stack(img_stack, axis=0)[None], "vector": np.concatenate(list(vec_stack))[None]}
            action_idx, _ = model.predict(obs, deterministic=True)
            action_idx = int(action_idx[0])

            game.set_action(actions[action_idx])
            for _ in range(frame_skip):
                game.advance_action(1)
                ep_reward += game.get_last_reward()
                if game.get_state() is not None:
                    frame = game.get_state().screen_buffer
                    if color:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # cv2.VideoWriter expects BGR
                    big = cv2.resize(frame, frame_size, interpolation=cv2.INTER_NEAREST)
                    writer.write(big)
                if game.is_episode_finished():
                    break

            if not game.is_episode_finished():
                state = game.get_state()
                img_stack.append(preprocess(state.screen_buffer))
                vec_stack.append(get_vector(state, start_x))

        success = not game.is_player_dead()
        ep_results.append(ep_reward)
        print(f"  [corridor eval] reward={ep_reward:.1f} success={success}")

    writer.release()
    game.close()
    return ep_results
