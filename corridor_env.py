import os

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd
from gymnasium import spaces

# normalization ceilings for deadly_corridor (52 starting bullets, 100 starting HP,
# ~1250 map units from start to the goal vest - measured empirically, successful
# episodes reach ~1256 before the level ends)
MAX_AMMO = 52.0
MAX_HEALTH = 100.0
CORRIDOR_LENGTH = 1250.0

BUTTON_ORDER = [
    vzd.Button.MOVE_LEFT,
    vzd.Button.MOVE_RIGHT,
    vzd.Button.ATTACK,
    vzd.Button.MOVE_FORWARD,
    vzd.Button.MOVE_BACKWARD,
    vzd.Button.TURN_LEFT,
    vzd.Button.TURN_RIGHT,
]


class CorridorEnv(gym.Env):
    """deadly_corridor.cfg wrapper: 7-button movement+combat action space,
    Dict observation (image + [health, ammo, progress-toward-goal]).
    Reward shaping: kill_reward (positive, per monster killed) + miss_penalty
    (negative, per wasted bullet) + health_penalty (negative, per HP lost).
    kill_reward is essential - without it, shooting only ever costs via the miss
    penalty and never pays off, so the policy rationally learns never to fire at
    all (confirmed empirically: 0% attack rate, 0 kills in 26/30 eval episodes
    before this was added).

    distance_scale / success_bonus / death_penalty rebalance the objective: the
    native WAD reward is dense distance shaping worth ~2200 over a full run vs
    only -100 for dying, so "rush to ~59% and die at the two-enemy ambush" nets
    ~+1200 - nearly reward-optimal (confirmed: 14% deterministic success, 0.21
    kills/ep, deaths clustered at the same chokepoint). Scaling distance by 0.1
    and adding terminal +500/-200 makes finishing >> dying-late. Defaults are
    neutral (1.0 / 0 / 0) so older training scripts behave as before."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, frame_skip=4, resolution=(84, 84), miss_penalty=-0.2, kill_reward=10.0,
                 health_penalty=-0.05, doom_skill=1, distance_scale=1.0, death_penalty=0.0,
                 success_bonus=0.0):
        super().__init__()
        self.frame_skip = frame_skip
        self.resolution = resolution
        self.miss_penalty = miss_penalty
        self.kill_reward = kill_reward
        self.health_penalty = health_penalty
        self.distance_scale = distance_scale
        self.death_penalty = death_penalty
        self.success_bonus = success_bonus

        self.game = vzd.DoomGame()
        self.game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
        self.game.set_window_visible(False)
        self.game.set_screen_format(vzd.ScreenFormat.GRAY8)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
        self.game.set_doom_skill(doom_skill)
        self.game.set_available_buttons(BUTTON_ORDER)
        self.game.set_available_game_variables(
            [vzd.GameVariable.HEALTH, vzd.GameVariable.AMMO2, vzd.GameVariable.POSITION_X, vzd.GameVariable.KILLCOUNT]
        )
        self.game.init()

        # KILLCOUNT tracked only for miss-penalty bookkeeping (ammo_used - kills_gained =
        # wasted shots) - not exposed in the vector observation, kills aren't the objective here
        self._health_idx, self._ammo_idx, self._posx_idx, self._kill_idx = 0, 1, 2, 3
        self._prev_ammo = None
        self._prev_kills = None
        self._prev_health = None
        self._start_x = None
        self._last_x = None

        n_buttons = len(BUTTON_ORDER)
        self.actions = np.eye(n_buttons, dtype=np.uint8).tolist()
        self.action_space = spaces.Discrete(n_buttons)

        image_space = spaces.Box(low=0, high=255, shape=(resolution[0], resolution[1], 1), dtype=np.uint8)
        vector_space = spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Dict({"image": image_space, "vector": vector_space})

    def set_skill(self, skill):
        """Called via VecEnv.env_method for live curriculum escalation - takes
        effect starting the next episode, no restart needed."""
        self.game.set_doom_skill(skill)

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
        if state is None:
            return np.zeros(3, dtype=np.float32)
        health = state.game_variables[self._health_idx]
        ammo = state.game_variables[self._ammo_idx]
        x = state.game_variables[self._posx_idx]
        progress = abs(x - self._start_x) / CORRIDOR_LENGTH
        return np.array(
            [
                np.clip(health / MAX_HEALTH, 0.0, 1.0),
                np.clip(ammo / MAX_AMMO, 0.0, 1.0),
                np.clip(progress, 0.0, 1.0),
            ],
            dtype=np.float32,
        )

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
        return self._get_obs(state), {}

    def step(self, action):
        reward = self.game.make_action(self.actions[action], self.frame_skip) * self.distance_scale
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
                if wasted > 0:
                    reward += self.miss_penalty * wasted

            if self.health_penalty != 0.0:
                damage_taken = max(self._prev_health - health, 0)
                if damage_taken > 0:
                    reward += self.health_penalty * damage_taken

            self._prev_ammo, self._prev_kills, self._prev_health = ammo, kills, health
            self._last_x = state.game_variables[self._posx_idx]

        info = {}
        if terminated:
            # KILLCOUNT stays readable after the episode ends - credit a kill landed
            # in the dying frame-skip window (matters exactly at the chokepoint,
            # where "trade a kill for a death" transitions would otherwise go unpaid)
            final_kills = float(self.game.get_game_variable(vzd.GameVariable.KILLCOUNT))
            if self._prev_kills is not None:
                terminal_kills_gained = max(final_kills - self._prev_kills, 0)
                if terminal_kills_gained > 0 and self.kill_reward != 0.0:
                    reward += self.kill_reward * terminal_kills_gained

            progress = float(np.clip(abs(self._last_x - self._start_x) / CORRIDOR_LENGTH, 0.0, 1.0))
            # progress gate: a timeout with the player alive is NOT a success - without
            # it, hiding at spawn until the clock runs out would read as success (and
            # collect success_bonus). _last_x is from the penultimate step, so real
            # finishes land at ~1.0 (clipped); 0.95 leaves safe margin.
            success = (not self.game.is_player_dead()) and progress >= 0.95
            reward += self.success_bonus if success else self.death_penalty

            info["success"] = success
            info["kills"] = final_kills
            info["progress"] = progress

        obs = self._get_obs(state)
        return obs, reward, terminated, False, info

    def close(self):
        self.game.close()
