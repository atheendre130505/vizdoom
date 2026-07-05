import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import CorridorProgressCallback, StopOnPlateauCallback, VideoOnMilestoneCallback
from corridor_env import CorridorEnv
from corridor_record import record_corridor_video

N_ENVS = 10
TOTAL_TIMESTEPS = 2_000_000  # generous ceiling - CorridorProgressCallback's stop
# condition (60% success at skill 5) is the real intended end, this just bounds worst case
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v2"
WARM_START = "checkpoints_corridor/best_model.zip"  # same architecture - direct PPO.load works

# v2 reward change: adds kill_reward (the missing piece - diagnosed 0% attack rate,
# 0 kills in 26/30 episodes without it) and a modest health_penalty (addresses
# "defending itself" - smaller than the one that made defend_the_center too passive,
# since here the agent also needs to advance, not just survive in place)
MISS_PENALTY = -0.2
KILL_REWARD = 10.0
HEALTH_PENALTY = -0.05

# the reward function changed substantially (new kill_reward) - the agent needs
# to relearn combat timing essentially from scratch, so re-walk the curriculum
# ladder rather than dropping it straight into skill 5. Stricter bar this time:
# 90% success over the last 1000 episodes (up from 70% over 100) before promoting;
# stop entirely once skill 5 reaches 60% over the same window.
MIN_SKILL, MAX_SKILL = 1, 5
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4  # moderate restart - not full 2.5e-4 (movement is already learned),
# but higher than a late-stage nudge since "when to fight" is a substantially new behavior
LR_EPSILON = 1e-6
DECAY_WINDOW = TOTAL_TIMESTEPS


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
    # fresh VecNormalize - reward function changed substantially (new kill_reward
    # term), old running stats don't apply to the new reward distribution
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.995)

    model = PPO.load(WARM_START, env=env)
    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON)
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
        min_episodes_for_check=100,  # report as soon as there's a reasonable sample, window grows to 1000
    )
    # patience set very high - this run's stop condition is the 60%-at-skill-5
    # target (via progress_cb), not reward plateau. Kept only as a best-model safety net.
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=100,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_corridor_v2",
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
        callback=[progress_cb, plateau_cb, ckpt_cb, video_cb],
        reset_num_timesteps=False,
    )
    model.save("ppo_corridor_v2_final")
    env.save("vecnormalize_corridor_v2.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
