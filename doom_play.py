import vizdoom as vzd
import os
import time

game = vzd.DoomGame()
# defend_the_center: monsters circle you, you TURN (arrow keys) and shoot (Ctrl).
# No strafing/mouse needed - keyboard only.
game.load_config(os.path.join(vzd.scenarios_path, "defend_the_center.cfg"))

game.set_window_visible(True)
game.set_mode(vzd.Mode.SPECTATOR)
game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)

# Force keyboard-only turning, no mouse look
game.add_game_args("+freelook 0 +sv_cheats 0")

game.init()

print("Controls: LEFT/RIGHT arrows = turn, CTRL = shoot")
print("Monsters spawn around you in a circle. Turn and shoot before they get close.")
print("Close the game window whenever you want to stop.")

episode = 0
while game.is_running():
    episode += 1
    game.new_episode()
    while not game.is_episode_finished() and game.is_running():
        state = game.get_state()
        game.advance_action()
        reward = game.get_last_reward()

    print(f"Episode {episode} finished. Total reward: {game.get_total_reward()}")
    time.sleep(1)

game.close()
print(f"Session ended after {episode} episodes.")
