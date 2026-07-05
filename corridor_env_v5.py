import os

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd
from gymnasium import spaces

from corridor_env import BUTTON_ORDER, CORRIDOR_LENGTH, MAX_AMMO, MAX_HEALTH

# deadly_corridor spawns exactly 6 monsters: 2x Zombieman, 2x ShotgunGuy, 2x ChaingunGuy
ENEMY_NAMES = {"Zombieman", "ShotgunGuy", "ChaingunGuy"}
N_ENEMIES = 6
# normalization ceiling for player->enemy distance (map is ~1250 units end to end)
MAX_ENEMY_DIST = 1300.0
# pistol deals ~10 dmg/hit, 52 bullets -> ~520 max cumulative damage dealt
MAX_DAMAGE = 600.0

# vector layout (all [0,1]):
#  0 health          1 ammo             2 progress (dist covered)
#  3 dist to goal    4 facing angle     5 shots fired
#  6 shots on target (kill-credited)    7 shots missed (wasted)
#  8 damage dealt (DAMAGECOUNT; 0 if engine doesn't track it here)
#  9 kills
# 10..27: per enemy slot 0..5 (first-seen order): [alive, visible now, distance]
VEC_SIZE = 10 + N_ENEMIES * 3


class CorridorEnvV5(gym.Env):
    """v5 of the deadly_corridor wrapper: same action space and reward shaping as
    CorridorEnv (v4 defaults baked in), but a much richer vector observation built
    from extra game variables (ANGLE, POSITION_Y, DAMAGECOUNT) and the labels
    buffer for per-enemy tracking.

    Per-enemy alive/dead inference: dead monsters disappear from the labels buffer
    almost immediately (probed empirically - corpse labels do NOT persist), but
    "not visible" alone also happens when an enemy is simply off-screen, so
    visibility can't be the alive signal. Instead: all 6 slots start alive
    (they all spawn alive), and each KILLCOUNT increment marks the most recently
    seen, closest still-alive enemy as dead - keeping sum(dead)==KILLCOUNT always.
    Attribution is heuristic when several enemies are near, but totals are exact.

    `record_frames=True` switches the engine to RGB24 (observations still get
    grayscale-converted, so the policy sees the identical distribution) and makes
    step() collect every intermediate tic's RGB frame in `last_tic_frames` for
    smooth color video recording."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, frame_skip=4, resolution=(84, 84), miss_penalty=-0.2, kill_reward=50.0,
                 health_penalty=0.0, doom_skill=3, distance_scale=0.1, death_penalty=-200.0,
                 success_bonus=500.0, living_penalty=0.0, record_frames=False):
        super().__init__()
        self.frame_skip = frame_skip
        self.resolution = resolution
        self.miss_penalty = miss_penalty
        self.kill_reward = kill_reward
        self.health_penalty = health_penalty
        self.distance_scale = distance_scale
        self.death_penalty = death_penalty
        self.success_bonus = success_bonus
        # anti-camping: a per-step cost is paid immediately and can't be dodged via
        # discounting, unlike the terminal death penalty (gamma=0.995 makes a death
        # 525 steps away worth only ~-15 in present value vs ~-164 forty steps away -
        # which is exactly why "camp at spawn, farm the two visible enemies, let the
        # clock run out" emerged as a local optimum at skill 3). Default 0 = off.
        self.living_penalty = living_penalty
        self.record_frames = record_frames
        self.last_tic_frames = []

        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
        self.game.set_window_visible(False)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24 if record_frames else vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_doom_skill(doom_skill)
        self.game.set_available_buttons(BUTTON_ORDER)
        self.game.set_available_game_variables([
            vzd.GameVariable.HEALTH,        # 0
            vzd.GameVariable.AMMO2,         # 1
            vzd.GameVariable.POSITION_X,    # 2
            vzd.GameVariable.KILLCOUNT,     # 3
            vzd.GameVariable.POSITION_Y,    # 4
            vzd.GameVariable.ANGLE,         # 5
            vzd.GameVariable.DAMAGECOUNT,   # 6
        ])
        self.game.set_labels_buffer_enabled(True)
        self.game.init()

        (self._health_idx, self._ammo_idx, self._posx_idx, self._kill_idx,
         self._posy_idx, self._angle_idx, self._dmg_idx) = range(7)
        self._prev_ammo = None
        self._prev_kills = None
        self._prev_health = None
        self._start_x = None
        self._last_x = None
        self._cum_wasted = 0.0
        # per-enemy registry: object_id -> slot index; slot state arrays
        self._enemy_slots = {}
        self._slot_alive = np.ones(N_ENEMIES, dtype=np.float32)
        self._slot_visible = np.zeros(N_ENEMIES, dtype=np.float32)
        self._slot_dist = np.ones(N_ENEMIES, dtype=np.float32)
        self._slot_last_seen = np.full(N_ENEMIES, -1, dtype=np.int64)
        self._step_count = 0

        n_buttons = len(BUTTON_ORDER)
        self.actions = np.eye(n_buttons, dtype=np.uint8).tolist()
        self.action_space = spaces.Discrete(n_buttons)

        image_space = spaces.Box(low=0, high=255, shape=(resolution[0], resolution[1], 1), dtype=np.uint8)
        vector_space = spaces.Box(low=0.0, high=1.0, shape=(VEC_SIZE,), dtype=np.float32)
        self.observation_space = spaces.Dict({"image": image_space, "vector": vector_space})

    def set_skill(self, skill):
        """Live curriculum escalation via VecEnv.env_method - next episode."""
        self.game.set_doom_skill(skill)

    def get_last_tic_frames(self):
        """RGB frames collected during the last step() (record_frames mode only)."""
        return self.last_tic_frames

    def _to_gray(self, buf):
        if not self.record_frames:
            return buf
        # match ViZDoom's native GRAY8 exactly: float32 BT.709, truncated (verified
        # 99.83% pixel-exact vs a seeded GRAY8 frame; cv2's BT.601 cvtColor differed
        # enough - mean ~0.94/px systematic - to knock the deterministic policy off
        # its winning trajectory at skill 5: 1/6 wins in record mode vs 79/100 native)
        f = buf.astype(np.float32)
        return (f[..., 0] * np.float32(0.2126) + f[..., 1] * np.float32(0.7152)
                + f[..., 2] * np.float32(0.0722)).astype(np.uint8)

    def _get_frame(self, state):
        if state is None:
            return np.zeros((*self.resolution, 1), dtype=np.uint8)
        frame = cv2.resize(
            self._to_gray(state.screen_buffer),
            (self.resolution[1], self.resolution[0]),
            interpolation=cv2.INTER_AREA,
        )
        return frame[..., None]

    def _update_enemy_slots(self, state):
        """Register newly seen enemies, refresh visibility/distance for this frame."""
        self._slot_visible[:] = 0.0
        if state is None:
            return
        px = state.game_variables[self._posx_idx]
        py = state.game_variables[self._posy_idx]
        for label in state.labels:
            if label.object_name not in ENEMY_NAMES:
                continue
            oid = label.object_id
            if oid not in self._enemy_slots:
                if len(self._enemy_slots) >= N_ENEMIES:
                    continue  # more ids than slots (shouldn't happen - 6 spawns)
                self._enemy_slots[oid] = len(self._enemy_slots)
            slot = self._enemy_slots[oid]
            if self._slot_alive[slot] == 0.0:
                continue  # already inferred dead - a lingering corpse label doesn't revive it
            dist = ((label.object_position_x - px) ** 2 + (label.object_position_y - py) ** 2) ** 0.5
            self._slot_visible[slot] = 1.0
            self._slot_dist[slot] = float(np.clip(dist / MAX_ENEMY_DIST, 0.0, 1.0))
            self._slot_last_seen[slot] = self._step_count

    def _mark_kills(self, n_new_kills):
        """Mark the n most-recently-seen, closest still-alive slots as dead so
        sum(dead slots) always equals KILLCOUNT."""
        for _ in range(int(n_new_kills)):
            candidates = [s for s in range(N_ENEMIES) if self._slot_alive[s] == 1.0 and self._slot_last_seen[s] >= 0]
            if not candidates:
                # kill registered before the victim was ever labeled - fall back to
                # any still-alive slot so the total stays consistent
                candidates = [s for s in range(N_ENEMIES) if self._slot_alive[s] == 1.0]
                if not candidates:
                    return
            # most recently seen first, then closest
            best = max(candidates, key=lambda s: (self._slot_last_seen[s], -self._slot_dist[s]))
            self._slot_alive[best] = 0.0
            self._slot_visible[best] = 0.0
            self._slot_dist[best] = 1.0

    def _get_vector(self, state):
        if state is None:
            return np.zeros(VEC_SIZE, dtype=np.float32)
        gv = state.game_variables
        health = gv[self._health_idx]
        ammo = gv[self._ammo_idx]
        x = gv[self._posx_idx]
        angle = gv[self._angle_idx]
        damage = gv[self._dmg_idx]
        kills = gv[self._kill_idx]
        progress = abs(x - self._start_x) / CORRIDOR_LENGTH
        shots_fired = max(MAX_AMMO - ammo, 0.0)
        on_target = max(shots_fired - self._cum_wasted, 0.0)

        base = np.array(
            [
                np.clip(health / MAX_HEALTH, 0.0, 1.0),
                np.clip(ammo / MAX_AMMO, 0.0, 1.0),
                np.clip(progress, 0.0, 1.0),
                np.clip(1.0 - progress, 0.0, 1.0),
                np.clip(angle / 360.0, 0.0, 1.0),
                np.clip(shots_fired / MAX_AMMO, 0.0, 1.0),
                np.clip(on_target / MAX_AMMO, 0.0, 1.0),
                np.clip(self._cum_wasted / MAX_AMMO, 0.0, 1.0),
                np.clip(damage / MAX_DAMAGE, 0.0, 1.0),
                np.clip(kills / N_ENEMIES, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        slots = np.stack([self._slot_alive, self._slot_visible, self._slot_dist], axis=1).reshape(-1)
        return np.concatenate([base, slots.astype(np.float32)])

    def _get_obs(self, state=None):
        if state is None:
            state = self.game.get_state()
        return {"image": self._get_frame(state), "vector": self._get_vector(state)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game.new_episode()
        state = self.game.get_state()
        self._start_x = state.game_variables[self._posx_idx]
        self._last_x = self._start_x
        self._prev_ammo = state.game_variables[self._ammo_idx]
        self._prev_kills = state.game_variables[self._kill_idx]
        self._prev_health = state.game_variables[self._health_idx]
        self._cum_wasted = 0.0
        self._enemy_slots = {}
        self._slot_alive[:] = 1.0
        self._slot_visible[:] = 0.0
        self._slot_dist[:] = 1.0
        self._slot_last_seen[:] = -1
        self._step_count = 0
        self.last_tic_frames = []
        self._update_enemy_slots(state)
        return self._get_obs(state), {}

    def _advance(self, action):
        """Advance frame_skip tics; returns native reward. In record_frames mode
        also collects every tic's RGB frame."""
        if not self.record_frames:
            return self.game.make_action(self.actions[action], self.frame_skip)
        self.last_tic_frames = []
        reward = 0.0
        self.game.set_action(self.actions[action])
        for _ in range(self.frame_skip):
            self.game.advance_action(1)
            reward += self.game.get_last_reward()
            s = self.game.get_state()
            if s is not None:
                self.last_tic_frames.append(s.screen_buffer.copy())
            if self.game.is_episode_finished():
                break
        return reward

    def step(self, action):
        self._step_count += 1
        reward = self._advance(action) * self.distance_scale + self.living_penalty
        terminated = self.game.is_episode_finished()
        state = self.game.get_state()

        if not terminated and self._prev_ammo is not None:
            ammo = state.game_variables[self._ammo_idx]
            kills = state.game_variables[self._kill_idx]
            health = state.game_variables[self._health_idx]

            kills_gained = max(kills - self._prev_kills, 0)
            if kills_gained > 0 and self.kill_reward != 0.0:
                reward += self.kill_reward * kills_gained

            if self.miss_penalty != 0.0:
                ammo_used = max(self._prev_ammo - ammo, 0)
                wasted = max(ammo_used - kills_gained, 0)
                self._cum_wasted += wasted
                if wasted > 0:
                    reward += self.miss_penalty * wasted

            if self.health_penalty != 0.0:
                damage_taken = max(self._prev_health - health, 0)
                if damage_taken > 0:
                    reward += self.health_penalty * damage_taken

            if kills_gained > 0:
                self._mark_kills(kills_gained)
            self._update_enemy_slots(state)

            self._prev_ammo, self._prev_kills, self._prev_health = ammo, kills, health
            self._last_x = state.game_variables[self._posx_idx]

        info = {}
        if terminated:
            # KILLCOUNT stays readable post-episode - credit kills landed in the
            # dying frame-skip window (same as v4)
            final_kills = float(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT))
            if self._prev_kills is not None:
                terminal_kills_gained = max(final_kills - self._prev_kills, 0)
                if terminal_kills_gained > 0 and self.kill_reward != 0.0:
                    reward += self.kill_reward * terminal_kills_gained

            progress = float(np.clip(abs(self._last_x - self._start_x) / CORRIDOR_LENGTH, 0.0, 1.0))
            # progress-gated success: timeout-alive is NOT a win (same as v4)
            success = (not self.game.is_player_dead()) and progress >= 0.95
            reward += self.success_bonus if success else self.death_penalty

            info["success"] = success
            info["kills"] = final_kills
            info["progress"] = progress

        obs = self._get_obs(state)
        return obs, reward, terminated, False, info

    def close(self):
        self.game.close()
