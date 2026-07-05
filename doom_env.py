import os

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd
from gymnasium import spaces

# normalization ceilings for defend_the_center (26 starting bullets, 100 starting HP)
MAX_AMMO = 26.0
MAX_KILLS = 26.0
MAX_HEALTH = 100.0


class VizdoomEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        scenario="basic.cfg",
        frame_skip=4,
        resolution=(84, 84),
        miss_penalty=0.0,
        health_penalty=0.0,
        survival_bonus=0.0,
        obs_include_vars=False,
    ):
        super().__init__()
        self.frame_skip = frame_skip
        self.resolution = resolution
        self.miss_penalty = miss_penalty
        self.health_penalty = health_penalty
        self.survival_bonus = survival_bonus
        self.obs_include_vars = obs_include_vars
        self._tracking = miss_penalty != 0.0 or health_penalty != 0.0 or obs_include_vars

        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, scenario))
        self.game.set_window_visible(False)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)

        # track ammo/kills/health so we can shape reward (missed shots, damage
        # taken) and/or hand them to the agent directly - these aren't visible
        # in pixels (no HUD rendered), so without this the agent can't "feel"
        # its own ammo/health, only infer indirectly from delayed reward
        if self._tracking:
            game_vars = list(self.game.get_available_game_variables())
            for var in (vzd.GameVariable.AMMO2, vzd.GameVariable.KILLCOUNT, vzd.GameVariable.HEALTH):
                if var not in game_vars:
                    game_vars.append(var)
            self.game.set_available_game_variables(game_vars)
        self._ammo_idx = None
        self._kill_idx = None
        self._health_idx = None
        self._prev_ammo = None
        self._prev_kills = None
        self._prev_health = None

        self.game.init()

        if self._tracking:
            game_vars = self.game.get_available_game_variables()
            self._ammo_idx = game_vars.index(vzd.GameVariable.AMMO2)
            self._kill_idx = game_vars.index(vzd.GameVariable.KILLCOUNT)
            self._health_idx = game_vars.index(vzd.GameVariable.HEALTH)

        n_buttons = self.game.get_available_buttons_size()
        self.actions = np.eye(n_buttons, dtype=np.uint8).tolist()
        self.action_space = spaces.Discrete(n_buttons)

        image_space = spaces.Box(low=0, high=255, shape=(resolution[0], resolution[1], 1), dtype=np.uint8)
        if self.obs_include_vars:
            vector_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
            self.observation_space = spaces.Dict({"image": image_space, "vector": vector_space})
        else:
            self.observation_space = image_space

    def _get_frame(self, state):
        if state is None:
            return np.zeros((*self.resolution, 1), dtype=np.uint8)
        frame = cv2.resize(
            state.screen_buffer,
            (self.resolution[1], self.resolution[0]),
            interpolation=cv2.INTER_AREA,
        )
        return frame[..., None]

    def _get_vector(self, state):
        if state is None or not self.obs_include_vars:
            return None
        ammo = state.game_variables[self._ammo_idx]
        kills = state.game_variables[self._kill_idx]
        health = state.game_variables[self._health_idx]
        return np.array(
            [
                np.clip(ammo / MAX_AMMO, 0.0, 1.0),
                np.clip(kills / MAX_KILLS, 0.0, 1.0),
                np.clip(health / MAX_HEALTH, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

    def _get_obs(self, state=None):
        if state is None:
            state = self.game.get_state()
        frame = self._get_frame(state)
        if not self.obs_include_vars:
            return frame
        vector = self._get_vector(state)
        if vector is None:
            vector = np.zeros(3, dtype=np.float32)
        return {"image": frame, "vector": vector}

    def _track_vars(self, state):
        if state is None:
            return
        self._prev_ammo = state.game_variables[self._ammo_idx]
        self._prev_kills = state.game_variables[self._kill_idx]
        self._prev_health = state.game_variables[self._health_idx]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game.new_episode()
        state = self.game.get_state()
        if self._tracking:
            self._track_vars(state)
        return self._get_obs(state), {}

    def step(self, action):
        reward = self.game.make_action(self.actions[action], self.frame_skip)
        terminated = self.game.is_episode_finished()
        state = self.game.get_state()

        if not terminated:
            if self.survival_bonus != 0.0:
                reward += self.survival_bonus

            if self._tracking and self._prev_ammo is not None:
                ammo = state.game_variables[self._ammo_idx]
                kills = state.game_variables[self._kill_idx]
                health = state.game_variables[self._health_idx]

                if self.miss_penalty != 0.0:
                    ammo_used = max(self._prev_ammo - ammo, 0)
                    kills_gained = max(kills - self._prev_kills, 0)
                    wasted_shots = max(ammo_used - kills_gained, 0)
                    if wasted_shots > 0:
                        reward += self.miss_penalty * wasted_shots

                if self.health_penalty != 0.0:
                    damage_taken = max(self._prev_health - health, 0)
                    if damage_taken > 0:
                        reward += self.health_penalty * damage_taken

                self._prev_ammo, self._prev_kills, self._prev_health = ammo, kills, health

        obs = self._get_obs(state)
        return obs, reward, terminated, False, {}

    def close(self):
        self.game.close()
