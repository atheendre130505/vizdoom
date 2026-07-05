# Threading fix (see train_corridor_v4.py) - must precede numpy/torch/cv2 imports,
# including inside every spawned worker (Windows re-executes this module in workers).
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

# 24 parallel envs: the proven-stable max on this laptop (6C/12T, 14.5GB RAM).
# 28-32 was considered and rejected - worker memory (~220MB each) would push into
# paging territory, which is slower AND crash-prone. 24 gave fps ~130-160 vs ~75 at 16.
N_ENVS = 24
TOTAL_TIMESTEPS = 6_000_000  # ceiling only - the stop condition is 60% success at skill 5
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor_v5"

# CNN weight-transfer source: the 90.3%-at-skill-2 checkpoint. The v5 observation
# vector (28 dims vs 3) makes full checkpoint loading impossible - the image branch
# (which carries most of the learned behavior: reading enemies/corridor from pixels)
# transfers intact, vector branch + heads reinitialize.
TRANSFER_SOURCE = "checkpoints_corridor_v4/best_success_model.zip"
CNN_OUTPUT_DIM = 512  # must match the source's NatureCNN features_dim

# rewards unchanged from the run that hit 90.3% at skill 2
MISS_PENALTY = -0.2
KILL_REWARD = 50.0
HEALTH_PENALTY = 0.0
DISTANCE_SCALE = 0.1
DEATH_PENALTY = -200.0
SUCCESS_BONUS = 500.0

MIN_SKILL, MAX_SKILL = 3, 5  # continuing the ladder - skills 1-2 are done (90%+)
PROMOTE_THRESHOLD = 0.9
STOP_THRESHOLD = 0.6
PROGRESS_WINDOW = 1000

INITIAL_LR = 1.5e-4
LR_EPSILON = 1e-6

# exploration: high initially, decaying slowly (user-requested change from the
# fixed-0.03 policy of v4) - the new vector branch needs early exploration to
# learn what the richer features mean, then progressively exploit
ENT_INITIAL = 0.03
ENT_FINAL = 0.005
ENT_DECAY_STEPS = 2_500_000


def make_lr_schedule(initial_lr, epsilon):
    def schedule(progress_remaining):
        return epsilon + (initial_lr - epsilon) * progress_remaining

    return schedule


def transfer_image_branch(old_state_dict, new_policy):
    """Same-key copy of the image feature extractor tensors (both source and target
    are MultiInputPolicy with identical CNN architecture); everything touching the
    vector branch or the post-concat heads has different shapes and stays fresh."""
    new_state_dict = new_policy.state_dict()
    transferred, skipped = 0, 0
    for name, param in old_state_dict.items():
        if "extractors.image." not in name:
            continue
        if name in new_state_dict and new_state_dict[name].shape == param.shape:
            new_state_dict[name] = param.clone()
            transferred += 1
        else:
            skipped += 1
    new_policy.load_state_dict(new_state_dict)
    print(f"[transfer] copied {transferred} CNN tensors, skipped {skipped} (shape/name mismatch)")


def make_env():
    def _init():
        env = CorridorEnvV5(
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
    # fresh VecNormalize: fresh model + new observation space (norm_obs stays off,
    # but reward running stats are tied to the policy's behavior distribution)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.995)

    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON)
    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=schedule,
        n_steps=512,
        batch_size=256,
        n_epochs=4,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=ENT_INITIAL,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(features_extractor_kwargs=dict(cnn_output_dim=CNN_OUTPUT_DIM)),
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    old_model = PPO.load(TRANSFER_SOURCE, device="cpu")
    transfer_image_branch(old_model.policy.state_dict(), model.policy)
    del old_model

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
    )
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=1000,  # saver only, never the stopper (reward drops at each promotion)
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
        every_steps=100_000,  # periodic skill-5 stress-test footage (color)
        record_fn=record_corridor_video_v5,
    )
    batch_cb = BatchReportCallback(batch_size=1000)

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[progress_cb, entropy_cb, plateau_cb, ckpt_cb, video_cb, batch_cb],
    )
    model.save("ppo_corridor_v5_final")
    env.save("vecnormalize_corridor_v5.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
