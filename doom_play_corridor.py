import os
import time

import vizdoom as vzd

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
game.set_doom_skill(1)  # start easy - same as what training is currently working on

game.set_window_visible(True)
game.set_mode(vzd.Mode.SPECTATOR)
game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
game.init()

print("Controls: default Doom scheme - UP/DOWN arrows = move forward/back,")
print("LEFT/RIGHT arrows = turn, ALT+LEFT/RIGHT (or strafe keys) = sidestep, CTRL = shoot.")
print("Goal: reach the green armor vest at the far end of the corridor without dying.")
print("This is skill=1 (easiest) - same difficulty training is currently working on.")
print("Close the game window whenever you want to stop.")

episode = 0
while game.is_running():
    episode += 1
    game.new_episode()
    while not game.is_episode_finished() and game.is_running():
        game.advance_action()

    if game.is_running():
        success = not game.is_player_dead()
        print(f"Episode {episode} finished. Total reward: {game.get_total_reward():.1f}  success={success}")
    time.sleep(1)

game.close()
print(f"Session ended after {episode} episodes.")
