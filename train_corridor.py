import multiprocessing as mp
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from callbacks import SkillCurriculumCallback, StopOnPlateauCallback, VideoOnMilestoneCallback
from corridor_env import CorridorEnv
from corridor_record import record_corridor_video

N_ENVS = 10  # benchmarked: real +5% throughput over 8, still leaves 2 threads for the trainer
TOTAL_TIMESTEPS = 1_000_000
LOG_DIR = "logs"
CHECKPOINT_DIR = "checkpoints_corridor"
DEFEND_BEST_CHECKPOINT = "checkpoints_defend_v5/best_model.zip"  # CNN weight-transfer source
CNN_OUTPUT_DIM = 512  # must match the transfer source's NatureCNN features_dim

MISS_PENALTY = -0.2
MIN_SKILL, MAX_SKILL = 1, 5
SUCCESS_THRESHOLD = 0.7

INITIAL_LR = 2.5e-4
LR_EPSILON = 1e-6
DECAY_WINDOW = TOTAL_TIMESTEPS


def make_lr_schedule(initial_lr, epsilon):
    def schedule(progress_remaining):
        return epsilon + (initial_lr - epsilon) * progress_remaining

    return schedule


def transfer_image_branch(old_state_dict, new_policy):
    """Both source (defend_the_center v5) and target (corridor) are MultiInputPolicy
    with the same nested naming (features_extractor[.pi_/.vf_].extractors.image.*) -
    a direct same-key copy, unlike train_defend_v5's flat->nested remap (that one
    converted FROM a pixels-only CnnPolicy, a different source architecture)."""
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
        env = CorridorEnv(miss_penalty=MISS_PENALTY, doom_skill=MIN_SKILL)
        return Monitor(env, info_keywords=("success",))

    return _init


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    env = SubprocVecEnv([make_env() for _ in range(N_ENVS)])
    env = VecFrameStack(env, n_stack=4)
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
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(features_extractor_kwargs=dict(cnn_output_dim=CNN_OUTPUT_DIM)),
        verbose=1,
        tensorboard_log=LOG_DIR,
    )

    old_model = PPO.load(DEFEND_BEST_CHECKPOINT, device="cpu")
    transfer_image_branch(old_model.policy.state_dict(), model.policy)
    del old_model

    curriculum_cb = SkillCurriculumCallback(
        check_freq=10_000,
        success_threshold=SUCCESS_THRESHOLD,
        min_episodes=20,
        min_skill=MIN_SKILL,
        max_skill=MAX_SKILL,
    )
    plateau_cb = StopOnPlateauCallback(
        check_freq=20_000,
        patience=16,
        min_delta=0.5,
        min_episodes=20,
        best_model_path=os.path.join(CHECKPOINT_DIR, "best_model"),
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // N_ENVS, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_corridor",
        save_vecnormalize=True,
    )
    video_cb = VideoOnMilestoneCallback(
        scenario="deadly_corridor.cfg",
        milestones=[],  # reward scale here is dense/unbounded (native shaping), not a clean
        # threshold to pick a priori - rely on periodic footage instead
        check_freq=20_000,
        min_episodes=20,
        n_episodes=5,
        out_dir="videos_corridor",
        every_steps=50_000,
        record_fn=record_corridor_video,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[curriculum_cb, plateau_cb, ckpt_cb, video_cb],
    )
    model.save("ppo_corridor_final")
    env.save("vecnormalize_corridor.pkl")
    env.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
