# Must run before numpy/torch/cv2 are imported (including in every spawned worker
# subprocess - Windows' spawn start method re-executes this whole module up to the
# __main__ guard, so these apply everywhere, not just in this process). Without this,
# each of the N_ENVS worker processes AND the main trainer process independently spin
# up to `os.cpu_count()` BLAS/torch threads, oversubscribing the 6 physical cores by
# ~10x and thrashing instead of parallelizing (observed: ~55-60% aggregate CPU use
# with N_ENVS=10 despite 12 logical threads being "available").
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

# rollout collection is dominated by ViZDoom env.step() (waiting on 10 subprocess
# workers), not by the tiny per-step policy forward pass - torch parallelism buys
# nothing there and only steals cycles from the workers during it. Gradient updates
# (n_epochs=4, batch_size=256) are small enough that single-threaded torch is fine too.
torch.set_num_threads(1)

# the "10 is optimal" figure in train_corridor.py's comment was benchmarked before
# the torch-threading fix above - back then every worker was independently thread-
# thrashing, so raising env count mostly added more thrashing, not more throughput.
# With threads pinned to 1/process, measured CPU usage at N_ENVS=10 was only ~15-20%
# (ViZDoom step + IPC is not continuously CPU-bound), so there's real headroom -
# 16 keeps 1-2 logical threads free for the main trainer process + OS.
N_ENVS = 16
TOTAL_TIMESTEPS = 3_000_000  # generous ceiling - the real end is CorridorProgressCallback's
# stop condition (60% success at skill 5); headroom for relearning combat + 5-rung climb
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v4"
# NOTE: this file was overwritten during the v3 run (it's a ~3.55M-step v3 policy with
# annealed ent_coef, not the original v2-era save) - still what we want: a reward-selected
# rush policy with movement fully learned, combat to be relearned under the new reward
WARM_START = "checkpoints_corridor_v2/best_model.zip"

# v4 reward redesign - the native WAD reward is dense distance shaping worth ~2200
# vs only -100 for dying, so "rush to 59% and die at the ambush" netted ~+1200,
# nearly reward-optimal (14% deterministic success, 0.21 kills/ep). Rebalanced so
# finishing >> dying-late and each kill is worth ~2x the whole scaled distance run.
MISS_PENALTY = -0.2
KILL_REWARD = 20.0
HEALTH_PENALTY = 0.0  # removed - redundant with terminal death penalty, and this exact
# penalty already hurt performance once in defend_the_center
DISTANCE_SCALE = 0.1  # breadcrumb, not the objective: full-run distance now ~220
DEATH_PENALTY = -200.0  # dying at the 59% chokepoint now nets ~-187, clearly bad
SUCCESS_BONUS = 500.0  # finishing ~720+ total, ~9x better than dying late

MIN_SKILL, MAX_SKILL = 1, 5
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6

ENT_COEF = 0.03  # fixed, no annealing - discovering "stop and fight" needs MORE
# exploration, not less; PPO.load restores the checkpoint's 0.005, must override


def make_lr_schedule(initial_lr, epsilon, progress_at_start):
    """Epsilon-floored linear decay that actually starts at initial_lr: with
    reset_num_timesteps=False the run begins at progress_remaining ~0.46 (3.55M
    of 6.55M steps already on the clock), so an unnormalized schedule would
    silently start at ~half the intended LR (this bit v2/v3)."""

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
    # fresh VecNormalize - reward function changed completely, old running stats
    # describe a distribution that no longer exists
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.995)

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
    # PPO.load restores ep_info_buffer from the checkpoint - old-reward-scale episode
    # stats (~2200/ep) that would poison StopOnPlateauCallback's mean (observed: it
    # immediately declared best=2221 and could never improve, guaranteeing an early
    # stop at patience). reset_num_timesteps=False keeps them, so clear manually.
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
        check_freq=20_000,  # status print every 15k-25k steps, per spec
        window=PROGRESS_WINDOW,
        promote_threshold=PROMOTE_THRESHOLD,
        stop_threshold=STOP_THRESHOLD,
        min_skill=MIN_SKILL,
        max_skill=MAX_SKILL,
        min_episodes_for_check=100,
        # "most reliable" checkpoint, by (skill, rolling success rate) - deliberately
        # separate from best-by-reward, which is how the rush-and-die policy got selected
        best_success_path=os.path.join(CHECKPOINT_DIR, "best_success_model"),
        vecnorm_path=os.path.join(CHECKPOINT_DIR, "vecnormalize_best_success.pkl"),
        # start/end-of-level footage: fires once at training start (skill 1, before any
        # v4-reward adaptation), once at the old skill right before each promotion, and
        # once at the new skill right after - plus a final clip when the 60%-at-skill-5
        # stop condition fires
        video_record_fn=record_corridor_video,
        video_out_dir="videos_corridor_v4/skill_transitions",
        video_n_episodes=3,
    )
    # best-reward saver only, never the stopper (progress_cb owns stopping): reward
    # legitimately DROPS on each skill promotion, so a no-improvement streak is
    # expected and patience must not be reachable within the 3M-step ceiling.
    # initial_best NOT carried over from v2/v3 - the reward scale changed.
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
