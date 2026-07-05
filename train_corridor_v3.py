import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import CorridorProgressCallback, EntropyAnnealCallback, StopOnPlateauCallback, VideoOnMilestoneCallback
from corridor_env import CorridorEnv
from corridor_record import record_corridor_video

N_ENVS = 10
TOTAL_TIMESTEPS = 2_000_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v2"  # same dir - this is a continuation, not a new lineage
WARM_START = "checkpoints_corridor_v2/ppo_corridor_v2_1190000_steps.zip"
VECNORM_PATH = "checkpoints_corridor_v2/ppo_corridor_v2_vecnormalize_1190000_steps.pkl"

# v2's reward (kill_reward=10.0, health_penalty=-0.05, miss_penalty=-0.2) already
# fixed the "never shoots" problem and got the deterministic policy to 100% at
# skill 1 - but the stochastic training-time success rate plateaued at ~85% for
# 13 straight checks (260k steps), stuck below the 90% promotion bar. Diagnosis:
# fixed ent_coef=0.02 keeps injecting exploration noise that the (already correct)
# policy doesn't need anymore at skill 1 - annealing it down should let the
# measured stochastic success rate catch up to the real deterministic capability.
MISS_PENALTY = -0.2
KILL_REWARD = 10.0
HEALTH_PENALTY = -0.05

MIN_SKILL, MAX_SKILL = 1, 5  # continuing at skill 1 - it never promoted before this restart
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

ENT_INITIAL = 0.02
ENT_FINAL = 0.005
ENT_DECAY_STEPS = 300_000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6


def make_lr_schedule(initial_lr, epsilon):
    def schedule(progress_remaining):
        return epsilon + (initial_lr - epsilon) * progress_remaining

    return schedule


def make_env():
    def _init():
        env = CorridorEnv(miss_penalty=MISS_PENALTY, kill_reward=KILL_REWARD, health_penalty=HEALTH_PENALTY, doom_skill=MIN_SKILL)
        return Monitor(env, info_keywords=("success",))

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    # reuse the running VecNormalize stats - reward function unchanged this time,
    # this is a continuation (just adding entropy annealing), not a redefinition
    env = VecNormalize.load(VECNORM_PATH, env)
    env.training = True
    env.norm_reward = True

    model = PPO.load(WARM_START, env=env)
    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON)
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
    )
    entropy_cb = EntropyAnnealCallback(
        initial_coef=ENT_INITIAL,
        final_coef=ENT_FINAL,
        decay_steps=ENT_DECAY_STEPS,
        start_step=model.num_timesteps,
    )
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=100,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
        initial_best=2175.02,  # preserve the true best across this restart
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_corridor_v3",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="deadly_corridor.cfg",
        milestones=[],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_corridor_v2",
        every_steps=50_000,
        record_fn=record_corridor_video,
    )

    model.learn(
        total_timesteps=model.num_timesteps + TOTAL_TIMESTEPS,
        callback=[progress_cb, entropy_cb, plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_corridor_v3_final")
    env.save("vecnormalize_corridor_v3.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
