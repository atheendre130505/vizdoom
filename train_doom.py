import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import StopOnPlateauCallback
from doom_env import VizdoomEnv

N_ENVS = 8  # benchmarked sweet spot for 6C/12T CPU, no GPU
TOTAL_TIMESTEPS = 1_000_000  # hard cap; plateau callback usually stops earlier
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints"


def make_env():
    def _init():
        env = VizdoomEnv(scenario="basic.cfg")
        return Monitor(env)

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # basic.cfg gives raw rewards up to -300/episode (living_reward=-1 x 300 tics).
    # Without normalizing, value_loss dwarfs policy_loss and PPO collapses the
    # policy into passivity within ~20k steps. Only normalize reward - obs stay
    # 0-255 uint8 images, which CnnPolicy already scales internally.
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=2.5e-4,
        n_steps=128,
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

    # Monitor wraps the base env, so ep_info_buffer["r"] stays in raw (unnormalized)
    # reward scale even though the policy trains on normalized rewards - thresholds
    # below are still calibrated against the real -300..+~90 range.
    plateau_cb = StopOnPlateauCallback(check_freq=20_000, patience=5, min_delta=0.5, min_episodes=20)
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_basic",
        save_vecnormalize=True,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb])
    model.save("ppo_doom_basic_final")
    env.save("vecnormalize.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
