# Same threading-contention fix as train_corridor_v4.py - must precede numpy/torch/cv2
# imports everywhere, including in every spawned worker subprocess.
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

from callbacks import CorridorProgressCallback, StopOnPlateauCallback, VideoOnMilestoneCallback
from corridor_env import CorridorEnv
from corridor_record import record_corridor_video

torch.set_num_threads(1)

N_ENVS = 16
TOTAL_TIMESTEPS = 3_000_000  # fresh budget for this leg (skill 2->5), same pattern as v4's own launch
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v4"  # same dir - this is a continuation, not a new experiment

# MANUALLY FORCED PROMOTION - not a warm-start from a fresh reward function. At skill 1,
# the rolling *stochastic* training success rate plateaued at ~73-85% (46 checks / ~920k
# steps, no upward trend, peak 84.6%) and never reached the 90% auto-promote threshold.
# Two independent clean deterministic evals on checkpoints from this same plateau window
# showed 95% (38/40) and 90% (36/40) TRUE success, with failures scattered near the finish
# line (96-99% progress), not clustered at any chokepoint - i.e. no rush-and-die
# regression, just a fixed gap between true capability and the noisy stochastic metric
# (ent_coef=0.03 is fixed with no annealing, by design, so this gap doesn't close on its
# own). Given confirmed-ready true capability, promoting manually rather than continuing
# to wait on a metric that may never clear 90% on its own.
WARM_START = "checkpoints_corridor_v4/ppo_corridor_v4_4700010_steps.zip"
VECNORM_START = "checkpoints_corridor_v4/ppo_corridor_v4_vecnormalize_4700010_steps.pkl"

# reward params unchanged from v4 - only the curriculum floor changes
MISS_PENALTY = -0.2
KILL_REWARD = 20.0
HEALTH_PENALTY = 0.0
DISTANCE_SCALE = 0.1
DEATH_PENALTY = -200.0
SUCCESS_BONUS = 500.0

MIN_SKILL, MAX_SKILL = 2, 5  # curriculum now starts at 2 - skill 1 is done
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6

ENT_COEF = 0.03  # unchanged - still fixed, no annealing


def make_lr_schedule(initial_lr, epsilon, progress_at_start):
    def schedule(progress_remaining):
        frac = min(progress_remaining / progress_at_start, 1.0)
        return epsilon + (initial_lr - epsilon) * frac

    return schedule


def make_env():
    def _init():
        env = CorridorEnv(
            miss_penalty=MISS_PENALTY,
            kill_reward=KILL_REWARD,
            health_penalty=HEALTH_PENALTY,
            distance_scale=DISTANCE_SCALE,
            death_penalty=DEATH_PENALTY,
            success_bonus=SUCCESS_BONUS,
            doom_skill=MIN_SKILL,
        )
        return Monitor(env, info_keywords=("success",))

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # continue the existing running stats (same reward function as the skill-1 leg,
    # just a harder difficulty from here on) rather than resetting to fresh
    env = VecNormalize.load(VECNORM_START, env)
    env.training = True
    env.norm_reward = True

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
    # same reasoning as v4's own launch: stale ep_info_buffer from the skill-1 leg
    # (rewards ~500-650) would poison StopOnPlateauCallback's baseline for skill 2,
    # which will legitimately look different under harder difficulty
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
        video_record_fn=record_corridor_video,
        video_out_dir="videos_corridor_v4/skill_transitions",
        video_n_episodes=3,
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
        name_prefix="ppo_corridor_v4",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="deadly_corridor.cfg",
        milestones=[],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_corridor_v4",
        every_steps=50_000,
        record_fn=record_corridor_video,
    )

    model.learn(
        total_timesteps=total,
        callback=[progress_cb, plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_corridor_v4_final")
    env.save("vecnormalize_corridor_v4.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
