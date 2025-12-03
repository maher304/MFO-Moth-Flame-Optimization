"""
mfo.py
Moth Flame Optimization (MFO) - full implementation with demo and visualization.

Usage:
    python mfo.py
This will run a demo optimization on the Rastrigin function (default), plot convergence,
and show a 2D contour + moth trajectories if dim == 2.

Author: Generated for user (MFO project)
Date: 2025
"""

from typing import Callable, Tuple, Optional, Dict
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from math import floor
try:
    from tqdm import trange
except Exception:
    trange = range

# ---------------------------
# Benchmark functions
# ---------------------------

def sphere(x: np.ndarray) -> float:
    """Sphere function (min at 0)."""
    return float(np.sum(x ** 2))

def rastrigin(x: np.ndarray) -> float:
    """Rastrigin function (multimodal). Global min at 0 with value 0."""
    n = x.size
    return float(10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))

def rosenbrock(x: np.ndarray) -> float:
    """Rosenbrock function (valley)."""
    x = x.flatten()
    return float(np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (x[:-1] - 1)**2))

# Map string -> function and recommended bounds
BENCHMARKS: Dict[str, Tuple[Callable[[np.ndarray], float], Tuple[float, float]]] = {
    "sphere": (sphere, (-5.12, 5.12)),
    "rastrigin": (rastrigin, (-5.12, 5.12)),
    "rosenbrock": (rosenbrock, (-2.048, 2.048)),
}

# ---------------------------
# Moth-Flame Optimization (MFO)
# ---------------------------

class MFO:
    """
    Moth-Flame Optimization (MFO) implementation.

    Parameters
    ----------
    fitness_func : Callable[[np.ndarray], float]
        The objective function to minimize. Accepts a numpy array (D,).
    lower_bound : float or np.ndarray
        Lower bound(s) for variables.
    upper_bound : float or np.ndarray
        Upper bound(s) for variables.
    n_moths : int
        Population size (number of moths).
    max_iter : int
        Maximum number of iterations.
    dim : int
        Dimensionality of the problem.
    seed : Optional[int]
        Random seed for reproducibility.
    """

    def __init__(
        self,
        fitness_func: Callable[[np.ndarray], float],
        lower_bound: float,
        upper_bound: float,
        n_moths: int = 40,
        max_iter: int = 500,
        dim: int = 30,
        seed: Optional[int] = None,
    ):
        self.fitness = fitness_func
        self.lower = np.array(lower_bound if np.ndim(lower_bound) else float(lower_bound))
        self.upper = np.array(upper_bound if np.ndim(upper_bound) else float(upper_bound))
        self.n_moths = n_moths
        self.max_iter = max_iter
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        # If scalar bounds given, expand to vector
        if self.lower.shape == () and self.upper.shape == ():
            self.lower = np.full(dim, float(self.lower))
            self.upper = np.full(dim, float(self.upper))

    def _initialize_population(self) -> np.ndarray:
        """Initialize moth positions uniformly in bounds."""
        pop = self.rng.uniform(self.lower, self.upper, size=(self.n_moths, self.dim))
        return pop

    @staticmethod
    def _ensure_bounds(pop: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Clip population to bounds."""
        return np.clip(pop, lower, upper)

    def run(self, verbose: bool = True) -> Dict:
        """
        Run MFO optimization.

        Returns a dict containing best solution, best fitness history, and final population.
        """
        # initialize
        moth_pos = self._initialize_population()  # shape (n_moths, dim)
        moth_fitness = np.array([self.fitness(moth_pos[i]) for i in range(self.n_moths)])
        # initialize flames as sorted moths by fitness
        flame_pos = moth_pos.copy()
        flame_fitness = moth_fitness.copy()

        # storage
        best_fitness_history = []
        best_solution = None
        best_fitness = np.inf

        # Main loop
        start_time = time.time()
        for t in trange(self.max_iter, desc="MFO iter", disable=not verbose):
            # Update flames (sorted best solutions so far)
            combined_idx = np.argsort(moth_fitness)
            # The first moths become flames (sorted by fitness ascending)
            flame_pos = moth_pos[combined_idx].copy()
            flame_fitness = moth_fitness[combined_idx].copy()

            # Update best
            if flame_fitness[0] < best_fitness:
                best_fitness = float(flame_fitness[0])
                best_solution = flame_pos[0].copy()

            best_fitness_history.append(best_fitness)

            # Number of flames decreases linearly (as per original MFO paper)
            # But many implementations keep full flames; we'll implement linear decrement
            max_flames = self.n_moths - floor((t / self.max_iter) * self.n_moths)
            if max_flames < 1:
                max_flames = 1

            # Parameter 'a' controls spiral shape and tightness (linearly decreases)
            a = -1 + (t * ((-1) / (self.max_iter)))

            # Update positions of moths
            new_moth_pos = np.empty_like(moth_pos)
            for i in range(self.n_moths):
                # Choose a flame for this moth. If i < max_flames use i-th flame, else random within max_flames
                if i < max_flames:
                    flame_idx = i
                else:
                    flame_idx = self.rng.integers(0, max_flames)

                flame = flame_pos[flame_idx]

                # Distance between moth and flame
                dist_to_flame = np.linalg.norm(flame - moth_pos[i])

                # Spiral function: S = D * exp(b * l) * cos(2πl) where l in [-1,1], b is constant
                # We'll implement standard variant with random l in [-1,1] and b = 1
                b = 1.0
                l = self.rng.uniform(-1, 1)
                # Note: keeping vector update per-dimension using scalar l
                # Modified spiral move
                new_pos = (dist_to_flame * np.exp(b * l) * np.cos(2 * np.pi * l)) * \
                          (flame - moth_pos[i]) / (dist_to_flame + 1e-9) + flame

                # Add some randomization for exploration (small perturbation)
                rand_pert = 0.001 * (self.rng.normal(size=self.dim) * (self.upper - self.lower))
                candidate = new_pos + rand_pert

                # bounds
                candidate = self._ensure_bounds(candidate, self.lower, self.upper)
                new_moth_pos[i] = candidate

            # Evaluate new moths
            moth_pos = new_moth_pos
            moth_fitness = np.array([self.fitness(moth_pos[i]) for i in range(self.n_moths)])

        total_time = time.time() - start_time
        result = {
            "best_solution": best_solution,
            "best_fitness": best_fitness,
            "fitness_history": np.array(best_fitness_history),
            "final_population": moth_pos,
            "final_fitnesses": moth_fitness,
            "time_sec": total_time,
        }
        if verbose:
            print(f"\nFinished. Best fitness: {best_fitness:.6e} in {total_time:.2f} sec.")
        return result

# ---------------------------
# Utilities: plotting & demo
# ---------------------------

def plot_convergence(history: np.ndarray, title: str = "Convergence curve", save: Optional[str] = None):
    plt.figure(figsize=(8, 5))
    plt.semilogy(history, linewidth=2)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.xlabel("Iteration")
    plt.ylabel("Best fitness (log scale)")
    plt.title(title)
    if save:
        plt.savefig(save, dpi=200, bbox_inches='tight')
        print(f"Saved convergence plot to {save}")
    plt.show()

def contour_and_trajectory(fitness_func: Callable[[np.ndarray], float],
                           lower: float,
                           upper: float,
                           best_solution: np.ndarray,
                           final_pop: np.ndarray,
                           title: str = "Contour + final positions",
                           save: Optional[str] = None):
    """
    Plot contour (2D only) of fitness + population final positions.
    """
    if best_solution.size != 2:
        print("Contour plot available only for 2D problems.")
        return

    res = 200
    x = np.linspace(lower, upper, res)
    y = np.linspace(lower, upper, res)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)
    for i in range(res):
        for j in range(res):
            Z[i, j] = fitness_func(np.array([X[i, j], Y[i, j]]))

    plt.figure(figsize=(8, 6))
    cs = plt.contourf(X, Y, Z, levels=60)
    plt.colorbar(cs)
    # plot final population
    plt.scatter(final_pop[:, 0], final_pop[:, 1], c='white', s=30, edgecolors='k', label='Final moths')
    plt.scatter(best_solution[0], best_solution[1], c='red', s=80, marker='*', label='Best solution')
    plt.title(title)
    plt.xlabel('x1')
    plt.ylabel('x2')
    plt.legend()
    if save:
        plt.savefig(save, dpi=200, bbox_inches='tight')
        print(f"Saved contour plot to {save}")
    plt.show()

# ---------------------------
# Demo / main
# ---------------------------

def demo(
    benchmark_name: str = "rastrigin",
    dim: int = 30,
    n_moths: int = 40,
    max_iter: int = 500,
    seed: Optional[int] = 42,
    save_plots: bool = True,
):
    """
    Demo run of MFO on a chosen benchmark.
    """
    if benchmark_name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {benchmark_name}. Choose from {list(BENCHMARKS.keys())}")

    func, (lb, ub) = BENCHMARKS[benchmark_name]
    print(f"Running MFO on {benchmark_name} (dim={dim}) with bounds [{lb}, {ub}]")

    mfo = MFO(
        fitness_func=func,
        lower_bound=lb,
        upper_bound=ub,
        n_moths=n_moths,
        max_iter=max_iter,
        dim=dim,
        seed=seed,
    )
    result = mfo.run(verbose=True)

    # save convergence plot
    plot_dir = "mfo_results"
    os.makedirs(plot_dir, exist_ok=True)
    conv_path = os.path.join(plot_dir, f"convergence_{benchmark_name}_D{dim}.png") if save_plots else None
    plot_convergence(result["fitness_history"], title=f"MFO on {benchmark_name} (D={dim})", save=conv_path)

    # if 2D, draw contours
    if dim == 2:
        contour_path = os.path.join(plot_dir, f"contour_{benchmark_name}_D2.png") if save_plots else None
        contour_and_trajectory(func, lb, ub, result["best_solution"], result["final_population"],
                               title=f"MFO final positions on {benchmark_name} (D=2)", save=contour_path)

    # print best solution snippet
    print("Best fitness:", result["best_fitness"])
    print("Best solution (first 10 components):", result["best_solution"][: min(10, result["best_solution"].size)])
    # Save best solution to file
    import json
    out = {
        "benchmark": benchmark_name,
        "dim": dim,
        "n_moths": n_moths,
        "max_iter": max_iter,
        "best_fitness": float(result["best_fitness"]),
        "best_solution": list(map(float, result["best_solution"].tolist())),
        "time_sec": float(result["time_sec"]),
    }
    with open(os.path.join(plot_dir, f"best_{benchmark_name}_D{dim}.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved best solution to {os.path.join(plot_dir, f'best_{benchmark_name}_D{dim}.json')}")

    return result

# ---------------------------
# If executed as script, run a demo
# ---------------------------

if __name__ == "__main__":
    # You can tweak these parameters freely
    RESULT = demo(
        benchmark_name="rastrigin",  # "sphere", "rastrigin", "rosenbrock"
        dim=30,                      # try dim=2 for contour figure
        n_moths=40,
        max_iter=300,
        seed=123,
        save_plots=True,
    )
