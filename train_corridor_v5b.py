# v5b = v5 + living_penalty nudge. Prepared in advance; launched only if the 300k
# checkpoint still shows the camping local optimum (progress pinned ~5% at skill 3).
# Warm-starts the full model from the latest v5 checkpoint (obs space unchanged, so
# plain PPO.load works - no weight surgery). See corridor_env_v5.py for the
# discounting math that makes camping rational without a per-step cost.
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import multiprocessing as mp

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import (
    BatchReportCallback,
    CorridorProgressCallback,
    EntropyAnnealCallback,
    StopOnPlateauCallback,
    VideoOnMilestoneCallback,
)
from corridor_env_v5 import CorridorEnvV5
from corridor_record_v5 import record_corridor_video_v5

torch.set_num_threads(1)

N_ENVS = 24
TOTAL_TIMESTEPS = 6_000_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v5"

WARM_START = "checkpoints_corridor_v5/ppo_corridor_v5_199968_steps.zip"  # 200k, deep in the camping optimum

MISS_PENALTY = -0.2
KILL_REWARD = 50.0
HEALTH_PENALTY = 0.0
DISTANCE_SCALE = 0.1
DEATH_PENALTY = -200.0
SUCCESS_BONUS = 500.0
# the nudge: felt immediately every step, immune to gamma-discounting. Math:
# camp-to-timeout ~525 steps -> -262 accumulated (+45 kills) = clearly bad;
# advance-and-die@50% w/2 kills ~60 steps -> ~-119; win ~120 steps -> ~+960.
# Ordering restored: win >> advance >> camp, without touching kill/success/death.
LIVING_PENALTY = -0.5

MIN_SKILL, MAX_SKILL = 3, 5
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6

# entropy anneal continues on the original v5 clock (0.03 -> 0.005 over the first
# 2.5M steps of v5 training) - reset_num_timesteps=False keeps num_timesteps, so
# start_step=0 preserves the schedule position
ENT_INITIAL = 0.03
ENT_FINAL = 0.005
ENT_DECAY_STEPS = 2_500_000


def make_lr_schedule(initial_lr, epsilon, progress_at_start):
    def schedule(progress_remaining):
        frac = min(progress_remaining / progress_at_start, 1.0)
        return epsilon + (initial_lr - epsilon) * frac

    return schedule


def make_env():
    def _init():
        env = CorridorEnvV5(
            miss_penalty=MISS_PENALTY,
            kill_reward=KILL_REWARD,
            health_penalty=HEALTH_PENALTY,
            distance_scale=DISTANCE_SCALE,
            death_penalty=DEATH_PENALTY,
            success_bonus=SUCCESS_BONUS,
            living_penalty=LIVING_PENALTY,
            doom_skill=MIN_SKILL,
        )
        return Monitor(env, info_keywords=("success",))

    return _init


def main():
    assert WARM_START is not None, "set WARM_START to the latest v5 checkpoint before launching"
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # fresh VecNormalize - reward function changed (living penalty added)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.995)

    model = PPO.load(WARM_START, env=env)
    if model.ep_info_buffer is not None:
        model.ep_info_buffer.clear()
    if model.ep_success_buffer is not None:
        model.ep_success_buffer.clear()
    total = model.num_timesteps + TOTAL_TIMESTEPS
    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON, progress_at_start=TOTAL_TIMESTEPS / total)
    model.lr_schedule = schedule
    model.learning_rate = schedule
    model.tensorboard_log = LOG_DIR

    progress_cb = CorridorProgressCallback(
        check_freq=20_000,
        window=PROGRESS_WINDOW,
        promote_threshold=PROMOTE_THRESHOLD,
        stop_threshold=STOP_THRESHOLD,
        min_skill=MIN_SKILL,
        max_skill=MAX_SKILL,
        min_episodes_for_check=100,
        best_success_path=os.path.join(CHECKPOINT_DIR, "best_success_model"),
        vecnorm_path=os.path.join(CHECKPOINT_DIR, "vecnormalize_best_success.pkl"),
        video_record_fn=record_corridor_video_v5,
        video_out_dir="videos_corridor_v5/skill_transitions",
        video_n_episodes=3,
    )
    entropy_cb = EntropyAnnealCallback(
        initial_coef=ENT_INITIAL,
        final_coef=ENT_FINAL,
        decay_steps=ENT_DECAY_STEPS,
        start_step=0,
    )
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=1000,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_corridor_v5",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="deadly_corridor.cfg",
        milestones=[],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=3,
        out_dir="videos_corridor_v5",
        every_steps=100_000,
        record_fn=record_corridor_video_v5,
    )
    batch_cb = BatchReportCallback(batch_size=1000)

    model.learn(
        total_timesteps=total,
        callback=[progress_cb, entropy_cb, plateau_cb, ckpt_cb, video_cb, batch_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_corridor_v5_final")
    env.save("vecnormalize_corridor_v5.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
