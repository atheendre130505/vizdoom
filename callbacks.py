import os
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from record_utils import record_agent_video


class StopOnPlateauCallback(BaseCallback):
    """Stops training early once rolling mean episode reward stops improving.
    If `best_model_path` is set, also snapshots the model every time the rolling
    mean hits a new best - so the peak policy survives even if reward later regresses."""

    def __init__(self, check_freq=20_000, patience=5, min_delta=0.5, min_episodes=20, best_model_path=None,
                 initial_best=-np.inf, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.patience = patience
        self.min_delta = min_delta
        self.min_episodes = min_episodes
        self.best_model_path = best_model_path
        self.best_mean_reward = initial_best
        self.no_improve_count = 0
        self._last_check = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check >= self.check_freq:
            self._last_check = self.num_timesteps
            if len(self.model.ep_info_buffer) >= self.min_episodes:
                mean_reward = float(np.mean([ep["r"] for ep in self.model.ep_info_buffer]))
                if self.verbose:
                    print(
                        f"[step {self.num_timesteps}] mean_reward={mean_reward:.2f} "
                        f"best={self.best_mean_reward:.2f} no_improve={self.no_improve_count}/{self.patience}"
                    )
                if mean_reward > self.best_mean_reward + self.min_delta:
                    self.best_mean_reward = mean_reward
                    self.no_improve_count = 0
                    if self.best_model_path is not None:
                        self.model.save(self.best_model_path)
                        if self.verbose:
                            print(f"[best] new best {mean_reward:.2f} -> saved {self.best_model_path}")
                else:
                    self.no_improve_count += 1
                if self.no_improve_count >= self.patience:
                    print(f"Plateau detected at step {self.num_timesteps} - stopping early.")
                    return False
        return True


class VideoOnMilestoneCallback(BaseCallback):
    """Records a short video of the current (deterministic) policy the first time
    rolling mean episode reward crosses each threshold in `milestones`, and
    (optionally) every `every_steps` timesteps regardless of reward - so warm-started
    runs whose reward already exceeds the low milestones still get progress videos."""

    def __init__(self, scenario, milestones, check_freq=20_000, min_episodes=20, n_episodes=5,
                 out_dir="videos", every_steps=None, obs_include_vars=False, record_fn=None, verbose=1):
        super().__init__(verbose)
        self.scenario = scenario
        self.milestones = sorted(milestones)
        self.check_freq = check_freq
        self.min_episodes = min_episodes
        self.n_episodes = n_episodes
        self.out_dir = out_dir
        self.every_steps = every_steps
        self.obs_include_vars = obs_include_vars
        # record_fn(model, out_path, n_episodes=...) -> list[float]; defaults to the
        # generic pixels/ammo-kills-health recorder. Scenarios with a different action
        # space or vector composition (e.g. deadly_corridor) must pass their own.
        self.record_fn = record_fn
        self._last_check = 0
        self._last_periodic = 0
        self._recorded = set()
        os.makedirs(out_dir, exist_ok=True)

    def _record(self, tag):
        scenario_name = self.scenario.replace(".cfg", "")
        out_path = os.path.join(self.out_dir, f"{scenario_name}_{tag}_step{self.num_timesteps}.mp4")
        if self.record_fn is not None:
            eval_rewards = self.record_fn(self.model, out_path, n_episodes=self.n_episodes)
        else:
            eval_rewards = record_agent_video(
                self.model, self.scenario, out_path, n_episodes=self.n_episodes, obs_include_vars=self.obs_include_vars
            )
        if self.verbose:
            print(f"[video] saved {out_path}  eval_rewards={eval_rewards}  eval_mean={np.mean(eval_rewards):.1f}")

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check >= self.check_freq:
            self._last_check = self.num_timesteps
            if len(self.model.ep_info_buffer) >= self.min_episodes:
                mean_reward = float(np.mean([ep["r"] for ep in self.model.ep_info_buffer]))
                for milestone in self.milestones:
                    if mean_reward >= milestone and milestone not in self._recorded:
                        self._recorded.add(milestone)
                        if self.verbose:
                            print(f"[video] mean_reward={mean_reward:.2f} crossed milestone {milestone}")
                        self._record(f"reward{milestone}")

        if self.every_steps is not None and self.num_timesteps - self._last_periodic >= self.every_steps:
            self._last_periodic = self.num_timesteps
            self._record("periodic")
        return True


class SkillCurriculumCallback(BaseCallback):
    """Escalates doom_skill live (no restart) once rolling success rate clears a
    threshold. Requires the env to expose set_skill() and report info["success"]
    on episode end (Monitor must be constructed with info_keywords=("success",))."""

    def __init__(self, check_freq=10_000, success_threshold=0.7, min_episodes=20,
                 min_skill=1, max_skill=5, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.success_threshold = success_threshold
        self.min_episodes = min_episodes
        self.current_skill = min_skill
        self.max_skill = max_skill
        self._last_check = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_check >= self.check_freq:
            self._last_check = self.num_timesteps
            if len(self.model.ep_info_buffer) >= self.min_episodes and self.current_skill < self.max_skill:
                successes = [bool(ep.get("success", False)) for ep in self.model.ep_info_buffer]
                success_rate = sum(successes) / len(successes)
                if self.verbose:
                    print(
                        f"[curriculum] step={self.num_timesteps} skill={self.current_skill} "
                        f"success_rate={success_rate:.0%} (n={len(successes)})"
                    )
                if success_rate >= self.success_threshold:
                    self.current_skill += 1
                    self.training_env.env_method("set_skill", self.current_skill)
                    print(f"[curriculum] escalating to skill={self.current_skill}")
        return True


class CorridorProgressCallback(BaseCallback):
    """Tracks success/kills/progress over a long rolling window (default 1000
    episodes) - independent of SB3's built-in ep_info_buffer, which is capped at
    100 and too short for the statistics wanted here. Requires the env to report
    info["success"]/info["kills"]/info["progress"] on episode end and expose
    set_skill(). Handles: periodic status printing, curriculum promotion, and
    the final stop condition (target success rate reached at max skill).

    If `best_success_path` is set, also snapshots the model whenever
    (current_skill, success_rate) beats the best seen so far *lexicographically* -
    higher skill always wins, so a 95% run at skill 1 never overwrites a 70% run
    at skill 3. This is the "most reliable" checkpoint, deliberately separate from
    StopOnPlateauCallback's best-by-reward (reward-best proved to be rush-and-die
    behavior, not reliability). `vecnorm_path` saves the matching VecNormalize
    stats alongside.

    If `video_record_fn` is set, also records a short clip at the start of
    training (skill=min_skill, before any adaptation) and at every skill
    transition - once at the old skill right before promoting ("end of level")
    and once at the new skill right after ("start of level"), plus a final one
    when the stop condition fires. `video_record_fn(model, out_path,
    n_episodes=..., doom_skill=...)` - matches record_corridor_video's signature."""

    def __init__(self, check_freq=20_000, window=1000, promote_threshold=0.9,
                 stop_threshold=0.6, min_skill=1, max_skill=5, min_episodes_for_check=100,
                 best_success_path=None, vecnorm_path=None, video_record_fn=None,
                 video_out_dir=None, video_n_episodes=3, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.window = window
        self.promote_threshold = promote_threshold
        self.stop_threshold = stop_threshold
        self.current_skill = min_skill
        self.max_skill = max_skill
        self.min_episodes_for_check = min_episodes_for_check
        self.best_success_path = best_success_path
        self.vecnorm_path = vecnorm_path
        self.video_record_fn = video_record_fn
        self.video_out_dir = video_out_dir
        self.video_n_episodes = video_n_episodes
        self._best_key = (-1, -1.0)  # (skill, success_rate), lexicographic
        self._last_check = 0
        self._history = deque(maxlen=window)

    def _record_video(self, tag, doom_skill):
        if self.video_record_fn is None:
            return
        os.makedirs(self.video_out_dir, exist_ok=True)
        out_path = os.path.join(self.video_out_dir, f"{tag}_step{self.num_timesteps}.mp4")
        rewards = self.video_record_fn(self.model, out_path, n_episodes=self.video_n_episodes, doom_skill=doom_skill)
        print(f"[video] {tag} saved {out_path} eval_rewards={rewards}")

    def _on_training_start(self) -> None:
        self._record_video(f"skill{self.current_skill}_start", self.current_skill)

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "success" in info:
                self._history.append(
                    dict(success=bool(info["success"]), kills=info.get("kills", 0.0), progress=info.get("progress", 0.0))
                )

        if self.num_timesteps - self._last_check >= self.check_freq:
            self._last_check = self.num_timesteps
            if len(self._history) >= self.min_episodes_for_check:
                n = len(self._history)
                success_rate = sum(h["success"] for h in self._history) / n
                mean_kills = sum(h["kills"] for h in self._history) / n
                mean_progress = sum(h["progress"] for h in self._history) / n
                print(
                    f"[status] step={self.num_timesteps} skill={self.current_skill} "
                    f"success_rate={success_rate:.1%} (n={n}/{self.window}) "
                    f"mean_kills={mean_kills:.2f} mean_progress={mean_progress:.1%}"
                )

                if self.best_success_path is not None and (self.current_skill, success_rate) > self._best_key:
                    self._best_key = (self.current_skill, success_rate)
                    self.model.save(self.best_success_path)
                    if self.vecnorm_path is not None:
                        vec_env = self.model.get_vec_normalize_env()
                        if vec_env is not None:
                            vec_env.save(self.vecnorm_path)
                    print(
                        f"[best-success] skill={self.current_skill} success_rate={success_rate:.1%} "
                        f"(n={n}) -> saved {self.best_success_path}"
                    )

                if self.current_skill == self.max_skill and success_rate >= self.stop_threshold:
                    print(f"[status] TARGET REACHED: {success_rate:.1%} success at skill {self.max_skill} - stopping.")
                    self._record_video(f"skill{self.current_skill}_end", self.current_skill)
                    return False

                if self.current_skill < self.max_skill and success_rate >= self.promote_threshold:
                    self._record_video(f"skill{self.current_skill}_end", self.current_skill)
                    self.current_skill += 1
                    self.training_env.env_method("set_skill", self.current_skill)
                    self._history.clear()  # fresh window - don't dilute with easier-skill episodes
                    print(f"[curriculum] escalating to skill={self.current_skill}")
                    self._record_video(f"skill{self.current_skill}_start", self.current_skill)
        return True


class EntropyAnnealCallback(BaseCallback):
    """Linearly decays model.ent_coef from initial_coef to final_coef over
    decay_steps. Unlike learning_rate, SB3's PPO stores ent_coef as a plain
    float used directly in the loss (not a schedule callable), so it can't be
    set once at construction - this callback updates model.ent_coef every step.
    Needed when a fixed ent_coef caps the *stochastic* training-time success
    rate below what the (already-good) deterministic policy can achieve."""

    def __init__(self, initial_coef, final_coef, decay_steps, start_step=0, verbose=1):
        super().__init__(verbose)
        self.initial_coef = initial_coef
        self.final_coef = final_coef
        self.decay_steps = decay_steps
        self.start_step = start_step
        self._last_printed = None

    def _on_step(self) -> bool:
        progress = min(max(self.num_timesteps - self.start_step, 0) / self.decay_steps, 1.0)
        new_coef = self.initial_coef + (self.final_coef - self.initial_coef) * progress
        self.model.ent_coef = new_coef
        milestone = round(progress, 2)
        if self.verbose and milestone != self._last_printed and milestone in (0.0, 0.25, 0.5, 0.75, 1.0):
            print(f"[entropy] step={self.num_timesteps} ent_coef={new_coef:.4f} (progress={progress:.0%})")
            self._last_printed = milestone
        return True


class BatchReportCallback(BaseCallback):
    """Reports raw kill count and goal-reach count over discrete, non-overlapping
    batches of `batch_size` episodes - NOT a rolling average like
    CorridorProgressCallback's window (which smooths across overlapping checks).
    One line printed every time `batch_size` more episodes finish, covering only
    that batch, then counters reset to zero for the next batch. Requires the env
    to report info["success"]/info["kills"] on episode end (same as
    CorridorProgressCallback - both can watch the same info stream)."""

    def __init__(self, batch_size=1000, verbose=1):
        super().__init__(verbose)
        self.batch_size = batch_size
        self._episode_count = 0
        self._batch_kills = 0.0
        self._batch_successes = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "success" in info:
                self._episode_count += 1
                self._batch_kills += info.get("kills", 0.0)
                self._batch_successes += int(bool(info["success"]))
                if self._episode_count % self.batch_size == 0:
                    lo = self._episode_count - self.batch_size + 1
                    print(
                        f"[batch] episodes {lo}-{self._episode_count}: "
                        f"goal reached {self._batch_successes}/{self.batch_size} times, "
                        f"total kills={self._batch_kills:.0f} (mean {self._batch_kills / self.batch_size:.2f}/episode)"
                    )
                    self._batch_kills = 0.0
                    self._batch_successes = 0
        return True
