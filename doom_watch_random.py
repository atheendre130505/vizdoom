import os
import random
import time

import vizdoom as vzd

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "defend_the_center.cfg"))
game.set_window_visible(True)
game.set_mode(vzd.Mode.PLAYER)
game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
game.init()

actions = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # TURN_LEFT, TURN_RIGHT, ATTACK

print("Watching an UNTRAINED (random-action) agent play defend_the_center.")
print("This is the starting point before PPO training.")

episodes = 3
for ep in range(episodes):
    game.new_episode()
    while not game.is_episode_finished():
        game.make_action(random.choice(actions))
        time.sleep(1 / 35)  # pace to real Doom tic rate for visible playback
    print(f"Episode {ep + 1} reward: {game.get_total_reward()}")
    time.sleep(1)

game.close()
print("Preview done.")
