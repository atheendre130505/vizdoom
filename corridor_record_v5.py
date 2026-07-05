import cv2
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from corridor_env_v5 import CorridorEnvV5


def record_corridor_video_v5(
    model,
    out_path,
    n_episodes=3,
    doom_skill=5,
    fps=35,
    upscale=3,
    record_res=(160, 120),
    n_stack=4,
    **env_kwargs,
):
    """Color video recorder for the v5 env. Unlike the old hand-mirrored recorder,
    this drives an actual CorridorEnvV5 (record_frames=True) through the same
    DummyVecEnv+VecFrameStack pipeline used in evaluation, so the policy sees
    exactly the training observation - the RGB frames are just a side-channel
    pulled off the env after each step. Signature matches what
    CorridorProgressCallback and VideoOnMilestoneCallback expect."""

    def make_env():
        return CorridorEnvV5(doom_skill=doom_skill, record_frames=True, **env_kwargs)

    vec_env = DummyVecEnv([make_env])
    vec_env = VecFrameStack(vec_env, n_stack=n_stack)

    frame_size = (record_res[0] * upscale, record_res[1] * upscale)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size, isColor=True)

    ep_results = []
    obs = vec_env.reset()
    ep_reward = 0.0
    while len(ep_results) < n_episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, infos = vec_env.step(action)
        ep_reward += float(reward[0])
        for frame in vec_env.env_method("get_last_tic_frames")[0]:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(cv2.resize(bgr, frame_size, interpolation=cv2.INTER_NEAREST))
        if done[0]:
            info = infos[0]
            print(f"  [corridor eval v5] reward={ep_reward:.1f} success={info.get('success')} "
                  f"kills={info.get('kills')} progress={info.get('progress', 0.0):.1%}")
            ep_results.append(ep_reward)
            ep_reward = 0.0

    writer.release()
    vec_env.close()
    return ep_results
