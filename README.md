# ViZDoom Deadly Corridor Agent — PPO with Rich Observations

A vision-based reinforcement learning agent that solves the ViZDoom `deadly_corridor` scenario at the highest difficulty (skill 5) with **79% deterministic success rate** and an average of **5.53 out of 6 enemy kills per episode**. Trained using Stable-Baselines3 PPO with multimodal observations (CNN vision + 28-dimensional tactical vector) and a carefully-tuned reward function that overcomes discount-driven local optima.

## Results

| Metric | Value |
|--------|-------|
| **Skill 5 Success Rate** | **79/100 (79%)** deterministic evaluation |
| **Mean Kills per Episode** | **5.53 / 6 enemies** |
| **Mean Progress (on failures)** | **89.2%** of corridor distance |
| **Total Training Steps** | ~940k (skill 3→4→5 curriculum) |
| **Wall-Clock Training Time** | ~14 hours (6-core AMD Ryzen 5500U, 24 parallel envs) |

### Skill Progression

- **Skill 1**: 90% → Skill 2 (warm-start from prior work)
- **Skill 2**: 90.3% → Skill 3 (v5 env + new observation space)
- **Skill 3**: 91.5% (post-nudge with living penalty) → Skill 4
- **Skill 4**: 96% deterministic (24/25 wins) → Skill 5
- **Skill 5**: **79% deterministic (79/100 wins)** — GOAL ACHIEVED

## Architecture

### Observation Space (Dict)

**Image**: 4-stacked 84×84 grayscale frames (via VecFrameStack)
- Source: ViZDoom native GRAY8 buffer, matched exactly via BT.709 color space
- Processed through NatureCNN feature extractor (512 output dims, transferred from skill-2 checkpoint)

**Vector** (28 continuous [0, 1] features):
- **Agent state** (5): health (0–100), ammo (0–52), progress % (0–100%), distance-to-goal % (0–100%), facing angle (0–360°)
- **Ammo accounting** (3): total shots fired, shots on target (kill-credited), shots missed (waste penalty)
- **Combat** (2): cumulative damage dealt (DAMAGECOUNT), enemy kills (0–6)
- **Per-enemy tracking** (18 = 6 enemies × 3 values each):
  - Alive status (inferred from KILLCOUNT delta + labels buffer intersection)
  - Currently visible (in labels buffer)
  - Normalized distance (0–1300 units map width)

**MultiInputPolicy**: concatenates image CNN features + vector dense layer → shared policy/value heads.

### Reward Function (Final)

```
reward = native_distance × distance_scale  +  living_penalty
       + kill_reward × kills_gained
       + miss_penalty × wasted_shots
       + (success_bonus OR death_penalty) [terminal only]
```

| Component | Value | Rationale |
|-----------|-------|-----------|
| `distance_scale` | 0.1 | Scale down native reward; corridor gives ~2200 for full distance (too dominant) |
| `kill_reward` | +50 | Heavy incentive to engage; learned 5.53/6 kills/episode average |
| `success_bonus` | +500 | Terminal reward for winning (progress ≥ 95%, alive at episode end) |
| `death_penalty` | −200 | Terminal: applies to deaths AND timeouts-without-progress |
| `miss_penalty` | −0.2 | Per-shot waste penalty; encourages ammo discipline |
| `living_penalty` | −0.5 | **Crucial nudge** (see below); per-step cost, discount-immune |
| `health_penalty` | 0.0 | Disabled; not bottleneck in this scenario |

### The Living Penalty — Solving the Camping Local Optimum

After expanding the observation space from 3 to 28 dimensions (vector branch reinitialized), the agent discovered a local optimum at skill 3: **camp at spawn, farm the 2 visible enemies, let the clock run out**. Root cause: PPO's discount factor (γ=0.995) dramatically reduces the felt cost of distant penalties.

**Math of the exploit:**
- Death 525 steps away (timeout): `−200 × 0.995^525 ≈ −15` (feels cheap)
- Death 40 steps away (mid-corridor): `−200 × 0.995^40 ≈ −164` (feels expensive)
- **Conclusion**: deferring death by 485 steps makes it ~11× cheaper — so camping looks better than advancing

**Fix**: a per-step cost cannot be discount-dodged. Adding `living_penalty = −0.5/step`:
- Camping to timeout (~525 steps): `−262.5 + 45 kills ≈ −217` (clearly bad)
- Advancing + dying at 50% (~60 steps): `−30 + 100 kills ≈ +70` (worth trying)
- Winning (~120 steps): `−60 + 300 kills + 500 bonus ≈ +740` (best)

**Result**: agent broke out of camping within ~100k steps; success climbed 0% → skill 5 in ~700k total steps post-nudge.

## Training Pipeline

### Environment: `corridor_env_v5.py`

- **CorridorEnvV5** wrapper around ViZDoom's deadly_corridor.cfg
- Multimodal observation (Dict with "image" and "vector" keys)
- Live curriculum via `set_skill()` (escalates skill on 90% rolling success)
- Deterministic success gate: progress ≥ 95% AND alive at timeout (timeout-without-progress is a loss)
- RGB→grayscale: BT.709 color space (verified 99.83% pixel-exact match to native GRAY8)
- Labels buffer enabled: per-frame object detection for enemy tracking

### Training Script: `train_corridor_v5b.py`

- **Parallelization**: 24 parallel environments (SubprocVecEnv)
  - Thread pinning mandatory on Windows: `OMP/MKL/OPENBLAS_NUM_THREADS=1` + `torch.set_num_threads(1)` per worker to prevent thrashing (6C/12T CPU, without this: ~55% CPU @ lower fps; with: ~18% CPU @ 130–160 fps)
  - ~220MB per worker + labels buffer overhead; 24 max safe on 14.5GB RAM
- **Learning**: PPO, learning_rate linearly decayed from 1.5e-4 to 1e-6
- **Entropy annealing**: 0.03 → 0.005 over 2.5M steps (exploration → exploitation)
- **VecNormalize**: fresh instance per reward redesign (separates reward stats from prior runs)
- **Callbacks**:
  - `CorridorProgressCallback`: rolling 1000-episode success window; auto-promotes at 90%, stops at 60% skill-5
  - `EntropyAnnealCallback`: smooth ent_coef decay
  - `BatchReportCallback`: discrete 1000-episode batch reports (goal-reaches, kill counts)
  - `CheckpointCallback`: saves every ~50k steps
  - `VideoOnMilestoneCallback`: color videos at skill transitions + periodic footage

### Warm-Start CNN Transfer

- Source: `checkpoints_corridor_v4/best_success_model.zip` (90.3% skill-2 checkpoint from prior session)
- Method: copy `model.policy.extractors.image.*` tensors only (CNN learned pixel interpretation stays; vector branch + heads reinitialize)
- Rationale: vision pipeline already knows corridor layout; new vector branch must learn what the richer sensors mean

### Video Recording: `corridor_record_v5.py`

- Deterministic evaluation via `DummyVecEnv([CorridorEnvV5(record_frames=True)])`
- CorridorEnvV5 with `record_frames=True` switches to RGB24, collects every tic's frame
- Color output: exact BT.709 grayscale conversion (same formula as observations) so policy sees identical distribution
- Result: color .mp4s that show what the agent actually "sees"

## Key Findings

1. **Stochastic ≠ Deterministic**: Training-time rolling success is misleading in both directions.
   - Skill 1: 84% stochastic (due to exploration noise) vs 95% deterministic
   - Skill 5: 100% stochastic (at training stop, n=162) vs 79% deterministic (100-episode eval)
   - **Always verify with ≥100-episode deterministic eval** before declaring victory

2. **Reward discounting can hide bugs**: Terminal penalties (death, timeout) are exponentially cheaper at large delays. Per-step costs are the reliable instrument.

3. **ViZDoom game variables are sparse**: DAMAGECOUNT and HITCOUNT don't track in deadly_corridor. Dead enemies vanish from labels buffer nearly instantly (no lingering corpses). No weapon pickups exist in the map. Only reliable signals: POSITION_{X,Y}, ANGLE, KILLCOUNT, HEALTH, AMMO2.

4. **Grayscale conversion matters**: cv2.cvtColor (BT.601) vs ViZDoom's native GRAY8 (BT.709) differ by ~0.94 pixels/frame on average — enough to drop deterministic success at skill 5 from 79% to 1/6 wins. Exact color space matching is essential for policy fidelity.

5. **Curriculum is robust**: Skill escalation (1→2→3→4→5) via rolling success thresholds was stable across all runs. No skill-regression or collapse.

## Running the Agent

### Prerequisites

```bash
pip install vizdoom stable-baselines3 gymnasium opencv-python numpy torch
```

### Evaluation (Deterministic)

```python
import torch
torch.set_num_threads(1)

from stable_baselines3 import PPO
from corridor_env_v5 import CorridorEnvV5
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

model = PPO.load("checkpoints_corridor_v5/best_success_model.zip", device="cpu")
env = DummyVecEnv([lambda: CorridorEnvV5(doom_skill=5, living_penalty=-0.5)])
env = VecFrameStack(env, n_stack=4)

obs = env.reset()
for _ in range(100):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    if done[0]:
        print(f"Success: {info[0]['success']}, Kills: {info[0]['kills']}, Progress: {info[0]['progress']:.1%}")
```

### Training (Warm-Start from Checkpoint)

Edit `train_corridor_v5b.py`:
- Set `WARM_START = "path/to/latest/checkpoint.zip"`
- Optionally adjust `LIVING_PENALTY`, `KILL_REWARD`, `N_ENVS`, `TOTAL_TIMESTEPS`

Then:
```bash
python train_corridor_v5b.py
```

Checkpoints and videos saved to `checkpoints_corridor_v5/` and `videos_corridor_v5/`.

### Recording Color Videos

```python
from corridor_record_v5 import record_corridor_video_v5

model = PPO.load("checkpoints_corridor_v5/best_success_model.zip", device="cpu")
record_corridor_video_v5(model, "output.mp4", n_episodes=3, doom_skill=5)
```

## Files

| File | Purpose |
|------|---------|
| `corridor_env_v5.py` | Core environment wrapper; multimodal Dict obs, labels-based enemy tracking, reward shaping |
| `corridor_record_v5.py` | Deterministic evaluation + color video recording |
| `train_corridor_v5b.py` | Full training pipeline (warm-start, multi-env, callbacks, curriculum) |
| `callbacks.py` | Custom SB3 callbacks: progress tracking, curriculum, entropy annealing, batch reporting |
| `corridor_env.py` | (Dependency) Base wrapper for ViZDoom deadly_corridor |
| `checkpoints_corridor_v5/best_success_model.zip` | Final trained model (79% skill 5) + VecNormalize pkl |

Gameplay videos are not tracked in this repo (large binaries); use `corridor_record_v5.py` to regenerate them locally from the checkpoint.

## Credits & Licensing

**ViZDoom** is developed by [Marek Wydmuch](http://www.wydmuch.poznan.pl/), [Michał Kempka](http://www.kempka.net/), [Grzegorz Runc](http://www.runc.poznan.pl/), [Jakub TDeS](http://www.imas.agh.edu.pl/), and [Cédric Beaulieu](https://github.com/beaulieu1986), and is licensed under the **GNU General Public License v3.0** ([COPYING](https://github.com/Farama-Foundation/ViZDoom/blob/master/COPYING)).

This project builds upon ViZDoom and inherits the GPLv3 license. The ViZDoom API, scenario files (deadly_corridor.cfg), and Doom engine are GPLv3-licensed.

**Stable-Baselines3** is licensed under the **MIT License** (used for PPO implementation).

**Dependencies**:
- [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) — GPLv3
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) — MIT
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) — MIT
- [PyTorch](https://pytorch.org/) — BSD
- OpenCV — Apache 2.0

See LICENSE file for full legal text.

## Citation

If you use this work in research or applications, please cite:

```bibtex
@misc{atheendre2026vizdoom_corridor_rl,
  author = {Atheendre},
  title = {ViZDoom Deadly Corridor Agent: Vision-Based PPO with Rich Tactical Observations},
  year = {2026},
  howpublished = {\url{https://github.com/atheendre130505/vizdoom}},
  note = {79\% deterministic success at skill 5; curriculum learning 1--5}
}
```

## Troubleshooting

**Issue**: "thread XX running in process after fork()"
- **Cause**: BLAS thread count not pinned before imports
- **Fix**: Ensure `train_corridor_v5b.py` header (OMP/MKL=1 + torch.set_num_threads(1)) runs BEFORE numpy/torch imports

**Issue**: Agent camps at spawn (progress ~5%, kills ~1/ep)
- **Cause**: Living penalty disabled (living_penalty=0.0 default)
- **Fix**: Set `living_penalty=-0.5` in CorridorEnvV5 constructor

**Issue**: Deterministic eval success drops from 79% to <10% with color video recording
- **Cause**: RGB→grayscale conversion mismatch (BT.601 vs BT.709)
- **Fix**: Confirm `corridor_env_v5.py` _to_gray() uses BT.709 (0.2126R + 0.7152G + 0.0722B), not cv2.cvtColor

**Issue**: Training fps is ~30–50 instead of 130–160
- **Cause**: N_ENVS too high OR thread thrashing
- **Fix**: Reduce N_ENVS to 20 or check Windows Resource Monitor for CPU throttling; verify thread pinning applied

## Author

Developed by Atheendre (atheendre@gmail.com) as a reinforcement learning exploration project.

---

**Last updated**: 2026-07-05  
**Status**: Complete — skill 5 solved with 79% deterministic success
