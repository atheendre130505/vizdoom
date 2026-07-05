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

from callbacks import BatchReportCallback, CorridorProgressCallback, StopOnPlateauCallback, VideoOnMilestoneCallback
from corridor_env import CorridorEnv
from corridor_record import record_corridor_video

torch.set_num_threads(1)

# bumped 16 -> 24 to push CPU utilization/throughput further per user request - the
# earlier finding (10 vs 16 didn't clearly improve throughput) was measured on a noisy
# short window; a larger jump is worth testing properly rather than assuming it plateaus.
# Memory check: ~220MB/worker x24 + ~750MB main =~6GB, safe within available RAM.
N_ENVS = 24
TOTAL_TIMESTEPS = 3_000_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v4"

WARM_START = "checkpoints_corridor_v4/ppo_corridor_v4_5400010_steps.zip"  # latest checkpoint, continuing
VECNORM_START = "checkpoints_corridor_v4/ppo_corridor_v4_vecnormalize_5400010_steps.pkl"

# kill_reward bumped 20 -> 50 (user wants a much more aggressive agent that clears
# nearly every enemy before finishing, not just the minimum needed to survive).
# Math check against the other terminal rewards: a full clear + finish still nets far
# more (~220 distance + 500 success + n_kills*50) than dying early with a few kills
# (e.g. 3 kills*50=150 + partial distance ~50-100 - 200 death penalty ~= break-even),
# so this doesn't reintroduce a "die for kills" exploit - finishing stays clearly best,
# it just makes skipping fights much more costly than before.
MISS_PENALTY = -0.2
KILL_REWARD = 50.0
HEALTH_PENALTY = 0.0
DISTANCE_SCALE = 0.1
DEATH_PENALTY = -200.0
SUCCESS_BONUS = 500.0

MIN_SKILL, MAX_SKILL = 2, 5  # still continuing from skill 2, not restarting the ladder
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6

ENT_COEF = 0.03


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
    # continue existing running stats - reward function is unchanged this time
    # (still kill_reward=50), only env count changed, so no need to reset
    env = VecNormalize.load(VECNORM_START, env)
    env.training = True
    env.norm_reward = True

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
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
    # per user request: a report every 1000 episodes (not a rolling average) showing
    # raw kills and goal-reach count for that specific batch
    batch_cb = BatchReportCallback(batch_size=1000)

    model.learn(
        total_timesteps=total,
        callback=[progress_cb, plateau_cb, ckpt_cb, video_cb, batch_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_corridor_v4_final")
    env.save("vecnormalize_corridor_v4.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
