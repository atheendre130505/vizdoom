import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import StopOnPlateauCallback, VideoOnMilestoneCallback
from doom_env import VizdoomEnv

N_ENVS = 8
TOTAL_TIMESTEPS = 1_000_000  # absolute cap (cumulative), not additional steps
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_defend_v4"
# continue from the LIVE trajectory (150k), not the safe 15.22 snapshot - the
# oscillation may be the policy working through something, not degrading
WARM_START = "checkpoints_defend_v4/ppo_doom_defend_v4_150000_steps.zip"
VECNORM_PATH = "checkpoints_defend_v4/ppo_doom_defend_v4_vecnormalize_150000_steps.pkl"
PRIOR_BEST = 15.22  # seed so a lower early reading doesn't overwrite the good checkpoint

MISS_PENALTY = -0.2
HEALTH_PENALTY = 0.0
SURVIVAL_BONUS = 0.01
ENT_COEF = 0.02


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
    # reuse the saved running stats from 150k instead of a fresh VecNormalize -
    # reward function hasn't changed, this is a continuation, not a new objective
    env = VecNormalize.load(VECNORM_PATH, env)
    env.training = True
    env.norm_reward = True

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
    model.tensorboard_log = LOG_DIR

    # patience doubled 8 -> 16 (320k steps of room): give the oscillation more
    # time to resolve instead of cutting it off mid-exploration
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=16,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
        initial_best=PRIOR_BEST,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_defend_v4b",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[16, 18, 20, 22],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_v4",
        every_steps=100_000,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,  # keep the real cumulative step count (continues from 150k)
    )
    model.save("ppo_doom_defend_v4b_final")
    env.save("vecnormalize_defend_v4b.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
