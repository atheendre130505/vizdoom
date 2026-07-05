import os
import time
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

CHECKPOINT = "checkpoints/ppo_doom_basic_100000_steps.zip"
N_EPISODES = 5
FRAME_SKIP = 4
RESOLUTION = (84, 84)  # matches training input


def preprocess(screen_buffer):
    return cv2.resize(screen_buffer, (RESOLUTION[1], RESOLUTION[0]), interpolation=cv2.INTER_AREA)


def main():
    model = PPO.load(CHECKPOINT)

    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "basic.cfg"))
    game.set_window_visible(True)
    game.set_mode(vzd.Mode.PLAYER)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
    game.init()

    n_buttons = game.get_available_buttons_size()
    actions = np.eye(n_buttons, dtype=np.uint8).tolist()

    print("Watching the TRAINED agent (100k steps, basic.cfg) play live.")

    for ep in range(N_EPISODES):
        game.new_episode()
        first_frame = preprocess(game.get_state().screen_buffer)
        stack = deque([first_frame] * 4, maxlen=4)
        ep_reward = 0.0

        while not game.is_episode_finished():
            obs = np.stack(stack, axis=0)[None]
            action_idx, _ = model.predict(obs, deterministic=True)
            action_idx = int(action_idx[0])

            game.set_action(actions[action_idx])
            for _ in range(FRAME_SKIP):
                game.advance_action(1)
                ep_reward += game.get_last_reward()
                time.sleep(1 / 35)
                if game.is_episode_finished():
                    break

            if not game.is_episode_finished():
                stack.append(preprocess(game.get_state().screen_buffer))

        print(f"Episode {ep + 1} reward: {ep_reward:.1f}")
        time.sleep(1)

    game.close()
    print("Done.")


if __name__ == "__main__":
    main()
