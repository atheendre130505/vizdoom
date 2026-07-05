import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import StopOnPlateauCallback, VideoOnMilestoneCallback
from doom_env import VizdoomEnv

N_ENVS = 8
TOTAL_TIMESTEPS = 1_000_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_defend_v3"
# warm-start from the shaped run's peak (mean_reward=13.87), not its final
# checkpoint (500k) - reward had already started regressing by then
WARM_START = "checkpoints_defend_shaped/ppo_doom_defend_shaped_400000_steps.zip"

MISS_PENALTY = -0.2  # doubled from -0.1: punish wasted bullets harder
HEALTH_PENALTY = -0.05  # new: punish damage taken (per HP lost)
SURVIVAL_BONUS = 0.01  # new: small per-step reward for staying alive
ENT_COEF = 0.04  # doubled from 0.02: more exploration


def make_env():
    def _init():
        env = VizdoomEnv(
            scenario="defend_the_center.cfg",
            miss_penalty=MISS_PENALTY,
            health_penalty=HEALTH_PENALTY,
            survival_bonus=SURVIVAL_BONUS,
        )
        return Monitor(env)

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # fresh VecNormalize - reward distribution changed again (health penalty +
    # survival bonus added, miss penalty doubled)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
    model.tensorboard_log = LOG_DIR

    plateau_cb = StopOnPlateauCallback(check_freq=20_000, patience=5, min_delta=0.5, min_episodes=20)
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_defend_v3",
        save_vecnormalize=True,
    )
    # native kill-count reward is what we actually care about for milestones,
    # not the shaped scale, but record_agent_video reports native reward anyway
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[3, 6, 10, 14, 18],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_v3",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb, video_cb], reset_num_timesteps=True)
    model.save("ppo_doom_defend_v3_final")
    env.save("vecnormalize_defend_v3.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
