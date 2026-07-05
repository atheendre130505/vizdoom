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
CHECKPOINT_DIR = "checkpoints_defend_shaped"
WARM_START = "checkpoints_defend/ppo_doom_defend_150000_steps.zip"
MISS_PENALTY = -0.1  # per bullet fired that didn't land a kill


def make_env():
    def _init():
        env = VizdoomEnv(scenario="defend_the_center.cfg", miss_penalty=MISS_PENALTY)
        return Monitor(env)

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # fresh VecNormalize (not the old run's stats) - the reward distribution has
    # changed now that missed shots are penalized, so old running mean/var don't apply
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    # warm-start from the un-shaped run's 150k checkpoint instead of from scratch -
    # it already knows how to aim/turn/shoot, just needs to learn to stop spraying
    model = PPO.load(WARM_START, env=env)
    model.ent_coef = 0.02
    model.tensorboard_log = LOG_DIR

    plateau_cb = StopOnPlateauCallback(check_freq=20_000, patience=5, min_delta=0.5, min_episodes=20)
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_defend_shaped",
        save_vecnormalize=True,
    )
    # shaped reward runs a bit lower than the unshaped run (missed shots now cost
    # -0.1 each), so milestones are shifted down slightly from [3,6,10,14,18]
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[2, 5, 8, 12, 16],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_shaped",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb, video_cb], reset_num_timesteps=True)
    model.save("ppo_doom_defend_shaped_final")
    env.save("vecnormalize_defend_shaped.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
