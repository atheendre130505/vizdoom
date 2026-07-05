import multiprocessing as mp
import os

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import StopOnPlateauCallback, VideoOnMilestoneCallback
from doom_env import VizdoomEnv

N_ENVS = 8
TOTAL_TIMESTEPS = 500_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_defend_v5"
OLD_CHECKPOINT = "checkpoints_defend_v4/ppo_doom_defend_v4_150000_steps.zip"
PRIOR_BEST = 15.22  # native reward reference from the pixels-only lineage

MISS_PENALTY = -0.2
HEALTH_PENALTY = 0.0
SURVIVAL_BONUS = 0.01
CNN_OUTPUT_DIM = 512  # matches the old NatureCNN's features_dim, required for weight transfer

INITIAL_LR = 2.5e-4
LR_EPSILON = 1e-6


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


def transfer_cnn_weights(old_state_dict, new_policy):
    """Copies the old pixels-only CNN feature extractor weights (cnn.*, linear.*)
    into the new Dict-obs policy's image branch (extractors.image.*), for all three
    feature-extractor prefixes (shared/pi/vf). New vector branch + merged heads stay
    randomly initialized - they're learning a genuinely new input, nothing to transfer."""
    new_state_dict = new_policy.state_dict()
    transferred, skipped = 0, 0
    for old_name, old_param in old_state_dict.items():
        if ".cnn." not in old_name and ".linear." not in old_name:
            continue
        if "features_extractor" not in old_name:
            continue
        prefix, rest = old_name.split("features_extractor.", 1)
        new_name = f"{prefix}features_extractor.extractors.image.{rest}"
        if new_name in new_state_dict and new_state_dict[new_name].shape == old_param.shape:
            new_state_dict[new_name] = old_param.clone()
            transferred += 1
        else:
            skipped += 1
    new_policy.load_state_dict(new_state_dict)
    print(f"[transfer] copied {transferred} CNN tensors, skipped {skipped} (shape/name mismatch)")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0, gamma=0.99)

    schedule = make_lr_schedule(INITIAL_LR, LR_EPSILON)
    model = PPO(
        "MultiInputPolicy",
        env,
        learning_rate=schedule,
        n_steps=256,
        batch_size=256,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(features_extractor_kwargs=dict(cnn_output_dim=CNN_OUTPUT_DIM)),
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    old_model = PPO.load(OLD_CHECKPOINT, device="cpu")
    transfer_cnn_weights(old_model.policy.state_dict(), model.policy)
    del old_model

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
        name_prefix="ppo_doom_defend_v5",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="defend_the_center.cfg",
        milestones=[16, 18, 20, 22],
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_defend_v5",
        every_steps=100_000,
        obs_include_vars=True,
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[plateau_cb, ckpt_cb, video_cb])
    model.save("ppo_doom_defend_v5_final")
    env.save("vecnormalize_defend_v5.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
