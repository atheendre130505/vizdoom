import vizdoom as vzd
import os
import time
import random
import multiprocessing as mp


def worker(steps, q):
    game = vzd.DoomGame()
    game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
    game.set_window_visible(False)
    game.set_screen_format(vzd.ScreenFormat.RGB24)
    game.set_screen_resolution(vzd.ScreenResolution.RES_160X120)
    game.init()

    actions = [
        [1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 1],
    ]
    game.new_episode()
    start = time.time()
    for _ in range(steps):
        if game.is_episode_finished():
            game.new_episode()
        game.make_action(random.choice(actions))
    elapsed = time.time() - start
    game.close()
    q.put(steps / elapsed)


def bench_n_envs(n, steps=1500):
    q = mp.Queue()
    procs = [mp.Process(target=worker, args=(steps, q)) for _ in range(n)]
    t0 = time.time()
    for p in procs:
        p.start()
    per_env_sps = [q.get() for _ in range(n)]
    for p in procs:
        p.join()
    wall = time.time() - t0
    total_sps = n * steps / wall
    return total_sps, sum(per_env_sps) / len(per_env_sps)


if __name__ == "__main__":
    mp.freeze_support()
    for n in [8, 10, 12]:
        total, avg_each = bench_n_envs(n)
        print(f"n_envs={n:2d}  total={total:8.1f} steps/sec  avg_per_env={avg_each:6.1f} steps/sec")
