import vizdoom as vzd
import os

game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "basic.cfg"))
game.set_window_visible(False)
game.set_screen_format(vzd.ScreenFormat.RGB24)
game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
game.init()

state = game.get_state()
print("Doom engine initialized OK")
print("Screen shape:", state.screen_buffer.shape)
print("Available buttons:", game.get_available_buttons())
print("Available game vars:", game.get_available_game_variables())

game.close()
print("Sanity check passed.")
