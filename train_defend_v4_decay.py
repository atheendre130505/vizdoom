import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import StopOnPlateauCallback, VideoOnMilestoneCallback
from doom_env import VizdoomEnv

N_ENVS = 8
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_defend_v4"
WARM_START = "checkpoints_defend_v4/ppo_doom_defend_v4_150000_steps.zip"
VECNORM_PATH = "checkpoints_defend_v4/ppo_doom_defend_v4_vecnormalize_150000_steps.pkl"
PRIOR_BEST = 15.22

MISS_PENALTY = -0.2
HEALTH_PENALTY = 0.0
SURVIVAL_BONUS = 0.01

INITIAL_LR = 2.5e-4
LR_EPSILON = 1e-6  # floor - never fully decays to 0
DECAY_WINDOW = 300_000  # steps over which lr decays from current level to epsilon


def make_lr_schedule(initial_lr, epsilon):
    """Linear decay vs SB3's progress_remaining (1.0 -> 0.0), floored at epsilon."""

    def schedule(progress_remaining):
        return epsilon + (initial_lr - epsilon) * progress_remaining

    return schedule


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
    env = VecNormalize.load(VECNORM_PATH, env)
    env.training = True
    env.norm_reward = True

    model = PPO.load(WARM_START, env=env)

    # PPO.load restores the ORIGINAL constant-lr schedule from when the model was
    # first constructed. Replacing lr_schedule directly (not just .learning_rate)
    # is required - the training loop calls self.lr_schedule(progress_remaining),
    # .learning_rate is only read once at _setup_model() time.
    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON)
    model.lr_schedule = schedule
    model.learning_rate = schedule
    model.tensorboard_log = LOG_DIR

    total_timesteps = model.num_timesteps + DECAY_WINDOW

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
        name_prefix="ppo_doom_defend_v4_decay",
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
        total_timesteps=total_timesteps,
        callback=[plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_doom_defend_v4_decay_final")
    env.save("vecnormalize_defend_v4_decay.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
