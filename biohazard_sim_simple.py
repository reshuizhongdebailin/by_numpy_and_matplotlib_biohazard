import argparse
import math
import random

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def wrap(v, size):
    return v % size


def random_dir():
    a = random.uniform(0, 2 * math.pi)
    return math.cos(a), math.sin(a)


def nearest(from_pos, targets):
    if not targets:
        return None, None, None
    fx, fy = from_pos
    best_d2 = float("inf")
    best_tx, best_ty = None, None
    for tx, ty in targets:
        dx = tx - fx
        dy = ty - fy
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_tx, best_ty = tx, ty
    return best_tx, best_ty, best_d2


def move_basic(points, speed, dt, size):
    out = []
    for x, y in points:
        ux, uy = random_dir()
        out.append((wrap(x + ux * speed * dt, size), wrap(y + uy * speed * dt, size)))
    return out


def move_upgrade_humans(humans, zombies, speed, dt, size):
    out = []
    for x, y in humans:
        zx, zy, d2 = nearest((x, y), zombies)
        if zx is None or d2 < 1e-12:
            ux, uy = random_dir()
        else:
            d = math.sqrt(d2)
            ux = (x - zx) / d
            uy = (y - zy) / d
        out.append((wrap(x + ux * speed * dt, size), wrap(y + uy * speed * dt, size)))
    return out


def move_upgrade_zombies(zombies, humans, speed, dt, size):
    out = []
    for x, y in zombies:
        hx, hy, d2 = nearest((x, y), humans)
        if hx is None or d2 < 1e-12:
            ux, uy = random_dir()
        else:
            d = math.sqrt(d2)
            ux = (hx - x) / d
            uy = (hy - y) / d
        out.append((wrap(x + ux * speed * dt, size), wrap(y + uy * speed * dt, size)))
    return out


def infect(humans, zombies, radius):
    r2 = radius * radius
    keep = []
    newz = []
    for hx, hy in humans:
        hit = False
        for zx, zy in zombies:
            dx = hx - zx
            dy = hy - zy
            if dx * dx + dy * dy <= r2:
                hit = True
                break
        if hit:
            newz.append((hx, hy))
        else:
            keep.append((hx, hy))
    return keep, zombies + newz


def run(mode, n, size, radius, max_steps, seed):
    random.seed(seed)

    humans = [(random.uniform(0, size), random.uniform(0, size)) for _ in range(n)]
    p0 = random.randrange(n)
    zombies = [humans[p0]]
    humans.pop(p0)

    alive_hist = [len(humans)]
    zombie_hist = [len(zombies)]
    step = 0

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 5))
    ax0.set_title("Simple Biohazard")
    ax0.set_xlim(0, size)
    ax0.set_ylim(0, size)
    ax0.set_aspect("equal")

    sc_h = ax0.scatter([], [], c="tab:blue", s=16, label="Human")
    sc_z = ax0.scatter([], [], c="tab:red", s=20, label="Zombie")
    ax0.legend(loc="upper right")

    ax1.set_title("Population")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Count")
    ln_h, = ax1.plot([], [], c="tab:blue", label="Alive")
    ln_z, = ax1.plot([], [], c="tab:red", label="Zombie")
    ax1.legend(loc="upper right")

    info = ax0.text(0.02, 1.02, "", transform=ax0.transAxes)

    def draw_state():
        if humans:
            sc_h.set_offsets(np.array(humans))
        else:
            sc_h.set_offsets(np.empty((0, 2)))

        if zombies:
            sc_z.set_offsets(np.array(zombies))
        else:
            sc_z.set_offsets(np.empty((0, 2)))

        x = np.arange(len(alive_hist))
        ln_h.set_data(x, alive_hist)
        ln_z.set_data(x, zombie_hist)
        ax1.set_xlim(0, max(20, len(x)))
        ax1.set_ylim(0, n + 5)
        info.set_text(f"mode={mode}, step={step}, alive={len(humans)}, zombie={len(zombies)}")

    def init():
        draw_state()
        return sc_h, sc_z, ln_h, ln_z, info

    def update(_):
        nonlocal humans, zombies, step
        if step < max_steps and humans:
            if mode == "basic":
                humans = move_basic(humans, speed=1.8, dt=1.0, size=size)
                zombies = move_basic(zombies, speed=2.0, dt=1.0, size=size)
            else:
                humans = move_upgrade_humans(humans, zombies, speed=1.8, dt=1.0, size=size)
                zombies = move_upgrade_zombies(zombies, humans, speed=2.4, dt=1.0, size=size)
            humans, zombies = infect(humans, zombies, radius)
            step += 1
            alive_hist.append(len(humans))
            zombie_hist.append(len(zombies))

        draw_state()
        return sc_h, sc_z, ln_h, ln_z, info

    ani = FuncAnimation(fig, update, init_func=init, interval=60, blit=False)
    fig._ani_ref = ani
    plt.tight_layout()
    plt.show()


def main():
    p = argparse.ArgumentParser(description="Very simple 2-mode biohazard simulation")
    p.add_argument("--mode", choices=["basic", "upgrade"], default="upgrade")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--size", type=float, default=100)
    p.add_argument("--radius", type=float, default=2.5)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.mode, a.n, a.size, a.radius, a.max_steps, a.seed)


if __name__ == "__main__":
    main()
