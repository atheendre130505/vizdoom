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
CHECKPOINT_DIR = "checkpoints_defend_v4"
# same warm-start as v3: the previous shaped run's peak (mean_reward=13.87)
WARM_START = "checkpoints_defend_shaped/ppo_doom_defend_shaped_400000_steps.zip"

MISS_PENALTY = -0.2   # unchanged from v3
HEALTH_PENALTY = 0.0  # removed per v3 post-mortem
SURVIVAL_BONUS = 0.01  # per step alive; ~+5.3 over a full 525-step episode
ENT_COEF = 0.02       # reverted from v3's 0.04 - doubling exploration hurt a tuned policy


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
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    model = PPO.load(WARM_START, env=env)
    model.ent_coef = ENT_COEF
    model.tensorboard_log = LOG_DIR

    # patience widened 5 -> 8 (160k steps): v3 was cut off while still adapting to a
    # changed reward function. best_model_path keeps the peak policy on disk.
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=8,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_doom_defend_v4",
        save_vecnormalize=True,
    )
    # milestones set ABOVE the warm-start's shaped reward (~14 per smoke test) so
    # they mark real progress, plus a periodic video every 100k steps regardless
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[16, 18, 20, 22],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_v4",
        every_steps=100_000,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb, video_cb], reset_num_timesteps=True)
    model.save("ppo_doom_defend_v4_final")
    env.save("vecnormalize_defend_v4.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
