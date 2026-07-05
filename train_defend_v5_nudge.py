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
CHECKPOINT_DIR = "checkpoints_defend_v5"
WARM_START = "checkpoints_defend_v5/best_model.zip"  # 24.18, not the regressed final
VECNORM_PATH = "checkpoints_defend_v5/ppo_doom_defend_v5_vecnormalize_500000_steps.pkl"
PRIOR_BEST = 24.18

MISS_PENALTY = -0.2
HEALTH_PENALTY = 0.0
SURVIVAL_BONUS = 0.01

# nudge: LR had decayed to ~1e-6 by the end of the last run, which is likely why
# it stopped improving. Restart moderately (not full 2.5e-4 - policy is already
# well-converged, a full-strength LR would destabilize it like v3's ent_coef
# mistake did) and raise the floor 10x so it never gets that starved again.
INITIAL_LR = 8e-5
LR_EPSILON = 1e-5
DECAY_WINDOW = 300_000


def make_lr_schedule(initial_lr, epsilon):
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
            obs_include_vars=True,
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
        name_prefix="ppo_doom_defend_v5_nudge",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[24, 25, 26],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_v5",
        every_steps=100_000,
        obs_include_vars=True,
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=[plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_doom_defend_v5_nudge_final")
    env.save("vecnormalize_defend_v5_nudge.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
