import vizdoom as vzd
import os
import time
import random

def bench_single_env(steps=2000):
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "defend_the_center.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.init()

    actions = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    game.new_episode()
    start = time.time()
    for _ in range(steps):
        if game.is_episode_finished():
            game.new_episode()
        game.make_action(random.choice(actions))
    elapsed = time.time() - start
    game.close()
    return steps / elapsed

if __name__ == "__main__":
    sps = bench_single_env()
    print(f"Single headless env: {sps:.1f} steps/sec")
