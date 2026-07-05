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
CHECKPOINT_DIR = "checkpoints_defend"


def make_env():
    def _init():
        env = VizdoomEnv(scenario="defend_the_center.cfg")
        return Monitor(env)

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # reward here is sparse (+1/kill, -1 on death, no living_reward) so magnitudes
    # are much smaller than basic.cfg, but keep normalization anyway - cheap safety
    # net against the same value/policy-loss imbalance that broke the first run.
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=2.5e-4,
        n_steps=256,  # episodes run ~525 steps (2100 tics / 4 skip), 7x longer than basic
        batch_size=256,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    plateau_cb = StopOnPlateauCallback(check_freq=20_000, patience=5, min_delta=0.5, min_episodes=20)
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_defend",
        save_vecnormalize=True,
    )
    # 26 starting bullets caps max reward around there; typical PPO runs on this
    # scenario land in the low-to-mid teens, so space milestones under that ceiling.
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[3, 6, 10, 14, 18],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend",
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb, video_cb])
    model.save("ppo_doom_defend_final")
    env.save("vecnormalize_defend.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
