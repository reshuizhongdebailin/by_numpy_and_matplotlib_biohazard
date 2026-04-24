import argparse
import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


@dataclass
class SimConfig:
    n_humans: int = 100
    world_size: float = 100.0
    infection_radius: float = 2.5
    dt: float = 1.0
    max_steps: int = 400
    mode: str = "upgrade"  # "basic" or "upgrade"
    human_speed_basic: float = 2.0
    zombie_speed_basic: float = 2.0
    human_speed_upgrade: float = 2.0
    zombie_speed_upgrade: float = 3.0
    seed: int = 42


def wrap_position(x: np.ndarray, L: float) -> np.ndarray:
    return np.mod(x, L)


def torus_delta(from_pos: np.ndarray, to_pos: np.ndarray, L: float) -> np.ndarray:
    """Shortest vector from from_pos to to_pos under periodic boundary."""
    delta = np.asarray(to_pos) - np.asarray(from_pos)
    return (delta + L / 2.0) % L - L / 2.0


def vec_norm(vx: float, vy: float) -> float:
    return math.sqrt(vx * vx + vy * vy)


class BiohazardSim:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        points = self.rng.uniform(0.0, cfg.world_size, size=(cfg.n_humans, 2))
        patient_zero = int(self.rng.integers(0, cfg.n_humans))

        self.zombies = points[patient_zero : patient_zero + 1].copy()
        self.humans = np.delete(points, patient_zero, axis=0)

        self.step_id = 0
        self.history_alive = [int(self.humans.shape[0])]
        self.history_zombie = [int(self.zombies.shape[0])]

    def _random_unit_vectors(self, n: int) -> np.ndarray:
        angles = self.rng.uniform(0.0, 2.0 * math.pi, size=n)
        return np.column_stack((np.cos(angles), np.sin(angles)))

    @staticmethod
    def _empty_points() -> np.ndarray:
        return np.empty((0, 2), dtype=float)

    def _move_basic(self):
        L = self.cfg.world_size
        dt = self.cfg.dt

        if self.humans.shape[0] > 0:
            h_dirs = self._random_unit_vectors(self.humans.shape[0])
            self.humans = wrap_position(self.humans + h_dirs * self.cfg.human_speed_basic * dt, L)

        if self.zombies.shape[0] > 0:
            z_dirs = self._random_unit_vectors(self.zombies.shape[0])
            self.zombies = wrap_position(self.zombies + z_dirs * self.cfg.zombie_speed_basic * dt, L)

    def _move_upgrade(self):
        L = self.cfg.world_size
        dt = self.cfg.dt

        # Humans flee from nearest zombie.
        if self.humans.shape[0] > 0 and self.zombies.shape[0] > 0:
            hz_delta = torus_delta(self.humans[:, None, :], self.zombies[None, :, :], L)
            hz_dist2 = np.sum(hz_delta * hz_delta, axis=2)
            nearest_idx = np.argmin(hz_dist2, axis=1)
            nearest_delta = hz_delta[np.arange(self.humans.shape[0]), nearest_idx]
            nearest_dist = np.sqrt(hz_dist2[np.arange(self.humans.shape[0]), nearest_idx])

            h_dirs = np.zeros_like(nearest_delta)
            nz = nearest_dist > 1e-9
            h_dirs[nz] = -nearest_delta[nz] / nearest_dist[nz, None]
            if np.any(~nz):
                h_dirs[~nz] = self._random_unit_vectors(np.count_nonzero(~nz))

            self.humans = wrap_position(self.humans + h_dirs * self.cfg.human_speed_upgrade * dt, L)

        # Zombies chase nearest human.
        if self.zombies.shape[0] > 0:
            if self.humans.shape[0] == 0:
                return

            zh_delta = torus_delta(self.zombies[:, None, :], self.humans[None, :, :], L)
            zh_dist2 = np.sum(zh_delta * zh_delta, axis=2)
            nearest_idx = np.argmin(zh_dist2, axis=1)
            nearest_delta = zh_delta[np.arange(self.zombies.shape[0]), nearest_idx]
            nearest_dist = np.sqrt(zh_dist2[np.arange(self.zombies.shape[0]), nearest_idx])

            z_dirs = np.zeros_like(nearest_delta)
            nz = nearest_dist > 1e-9
            z_dirs[nz] = nearest_delta[nz] / nearest_dist[nz, None]
            if np.any(~nz):
                z_dirs[~nz] = self._random_unit_vectors(np.count_nonzero(~nz))

            self.zombies = wrap_position(self.zombies + z_dirs * self.cfg.zombie_speed_upgrade * dt, L)

    def _infection_phase(self):
        if self.humans.shape[0] == 0 or self.zombies.shape[0] == 0:
            return

        L = self.cfg.world_size
        R2 = self.cfg.infection_radius * self.cfg.infection_radius

        delta = torus_delta(self.humans[:, None, :], self.zombies[None, :, :], L)
        dist2 = np.sum(delta * delta, axis=2)
        infected_mask = np.any(dist2 < R2, axis=1)

        newly_infected = self.humans[infected_mask]
        self.humans = self.humans[~infected_mask]
        if newly_infected.shape[0] > 0:
            self.zombies = np.vstack((self.zombies, newly_infected))

    def step(self):
        if self.cfg.mode == "basic":
            self._move_basic()
        else:
            self._move_upgrade()

        self._infection_phase()
        self.step_id += 1
        self.history_alive.append(int(self.humans.shape[0]))
        self.history_zombie.append(int(self.zombies.shape[0]))

    def is_done(self) -> bool:
        return self.humans.shape[0] == 0 or self.step_id >= self.cfg.max_steps


def run_animation(cfg: SimConfig):
    sim = BiohazardSim(cfg)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax_world, ax_curve = axes

    ax_world.set_title("Biohazard Simulation")
    ax_world.set_xlim(0, cfg.world_size)
    ax_world.set_ylim(0, cfg.world_size)
    ax_world.set_aspect("equal")
    ax_world.set_xlabel("X")
    ax_world.set_ylabel("Y")

    human_scatter = ax_world.scatter([], [], c="#3FA9F5", s=18, label="Human")
    zombie_scatter = ax_world.scatter([], [], c="#E23D3D", s=24, label="Zombie")
    ax_world.legend(loc="upper right")

    ax_curve.set_title("Population Curve")
    ax_curve.set_xlabel("Step")
    ax_curve.set_ylabel("Count")
    alive_line, = ax_curve.plot([], [], c="#3FA9F5", label="Alive")
    zombie_line, = ax_curve.plot([], [], c="#E23D3D", label="Zombie")
    ax_curve.legend(loc="upper right")

    text_info = ax_world.text(0.02, 1.02, "", transform=ax_world.transAxes)

    def init():
        if sim.humans.shape[0] > 0:
            human_scatter.set_offsets(sim.humans)
        else:
            human_scatter.set_offsets(sim._empty_points())

        if sim.zombies.shape[0] > 0:
            zombie_scatter.set_offsets(sim.zombies)
        else:
            zombie_scatter.set_offsets(sim._empty_points())

        x = list(range(len(sim.history_alive)))
        alive_line.set_data(x, sim.history_alive)
        zombie_line.set_data(x, sim.history_zombie)

        ax_curve.set_xlim(0, max(20, len(x)))
        ax_curve.set_ylim(0, cfg.n_humans + 5)

        info = (
            f"mode={cfg.mode}, step={sim.step_id}, "
            f"alive={sim.humans.shape[0]}, zombie={sim.zombies.shape[0]}"
        )
        text_info.set_text(info)
        return human_scatter, zombie_scatter, alive_line, zombie_line, text_info

    def update(_frame):
        if not sim.is_done():
            sim.step()

        if sim.humans.shape[0] > 0:
            human_scatter.set_offsets(sim.humans)
        else:
            human_scatter.set_offsets(sim._empty_points())

        if sim.zombies.shape[0] > 0:
            zombie_scatter.set_offsets(sim.zombies)
        else:
            zombie_scatter.set_offsets(sim._empty_points())

        x = list(range(len(sim.history_alive)))
        alive_line.set_data(x, sim.history_alive)
        zombie_line.set_data(x, sim.history_zombie)

        ax_curve.set_xlim(0, max(20, len(x)))
        ax_curve.set_ylim(0, cfg.n_humans + 5)

        info = (
            f"mode={cfg.mode}, step={sim.step_id}, "
            f"alive={sim.humans.shape[0]}, zombie={sim.zombies.shape[0]}"
        )
        text_info.set_text(info)

        return human_scatter, zombie_scatter, alive_line, zombie_line, text_info

    # Keep a strong reference to animation; otherwise it may be garbage-collected
    # and the figure will stay at an empty initial frame.
    anim = FuncAnimation(fig, update, init_func=init, interval=50, blit=False)
    fig._anim_ref = anim
    plt.tight_layout()
    plt.show()


def parse_args() -> SimConfig:
    parser = argparse.ArgumentParser(description="Biohazard spread simulation with periodic boundary")
    parser.add_argument("--mode", choices=["basic", "upgrade"], default="upgrade")
    parser.add_argument("--n", type=int, default=100, help="number of humans at t=0")
    parser.add_argument("--size", type=float, default=100.0, help="world size")
    parser.add_argument("--radius", type=float, default=2.5, help="infection radius")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    return SimConfig(
        n_humans=args.n,
        world_size=args.size,
        infection_radius=args.radius,
        max_steps=args.max_steps,
        mode=args.mode,
        seed=args.seed,
    )


if __name__ == "__main__":
    cfg = parse_args()
    run_animation(cfg)
