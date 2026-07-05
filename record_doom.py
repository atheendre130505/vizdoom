import os
from collections import deque

import cv2
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO

CHECKPOINT = "checkpoints/ppo_doom_basic_100000_steps.zip"
OUT_VIDEO = "doom_basic_agent.mp4"
N_EPISODES = 10
FRAME_SKIP = 4
RESOLUTION = (84, 84)  # matches training input
RECORD_RES = (160, 120)  # native game res
UPSCALE = 4
FPS = 35  # native Doom tic rate - one recorded frame per tic


def preprocess(screen_buffer):
    return cv2.resize(screen_buffer, (RESOLUTION[1], RESOLUTION[0]), interpolation=cv2.INTER_AREA)


def main():
    model = PPO.load(CHECKPOINT)

    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "basic.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.GRAY8)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.init()

    n_buttons = game.get_available_buttons_size()
    actions = np.eye(n_buttons, dtype=np.uint8).tolist()

    frame_size = (RECORD_RES[0] * UPSCALE, RECORD_RES[1] * UPSCALE)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_VIDEO, fourcc, FPS, frame_size, isColor=False)

    ep_rewards = []
    for ep in range(N_EPISODES):
        game.new_episode()
        first_frame = preprocess(game.get_state().screen_buffer)
        stack = deque([first_frame] * 4, maxlen=4)
        ep_reward = 0.0

        while not game.is_episode_finished():
            obs = np.stack(stack, axis=0)[None]  # (1, 4, 84, 84) channel-first
            action_idx, _ = model.predict(obs, deterministic=True)
            action_idx = int(action_idx[0])

            game.set_action(actions[action_idx])
            for _ in range(FRAME_SKIP):
                game.advance_action(1)
                ep_reward += game.get_last_reward()
                if game.get_state() is not None:
                    frame = game.get_state().screen_buffer
                    big = cv2.resize(frame, frame_size, interpolation=cv2.INTER_NEAREST)
                    writer.write(big)
                if game.is_episode_finished():
                    break

            if not game.is_episode_finished():
                stack.append(preprocess(game.get_state().screen_buffer))

        ep_rewards.append(ep_reward)
        print(f"Episode {ep + 1}: reward={ep_reward:.1f}")

    writer.release()
    game.close()
    print(f"Saved video: {OUT_VIDEO}")
    print(f"Mean reward over {N_EPISODES} episodes: {np.mean(ep_rewards):.1f}")


if __name__ == "__main__":
    main()
