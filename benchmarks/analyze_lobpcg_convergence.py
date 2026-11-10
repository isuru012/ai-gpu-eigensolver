
"""Experiment 02: CPU LOBPCG convergence on a clustered matrix."""

import csv
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import lobpcg

from benchmarks.matrix_cases import make_matrix


N = 100
K = 3
SEEDS = (42, 43, 44)
TOLERANCE = 1e-7
MAX_ITERATIONS = 300

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    A = make_matrix("clustered", n=N, seed=42)
    rows = []

    fig, ax = plt.subplots(figsize=(9, 5))

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, K))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")

            eigenvalues, eigenvectors, residual_history = lobpcg(
                A,
                X,
                largest=False,
                tol=TOLERANCE,
                maxiter=MAX_ITERATIONS,
                retResidualNormsHistory=True,
            )

        history = np.asarray(residual_history, dtype=float)

        if history.ndim != 2 or history.shape[1] != K:
            raise ValueError(
                f"Unexpected residual history shape: {history.shape}"
            )

        # Maximum residual among the requested eigenpairs
        max_history = np.max(history, axis=1)

        # Independently recompute the returned solution's residuals
        final_residuals = np.linalg.norm(
            A @ eigenvectors - eigenvectors * eigenvalues,
            axis=0,
        )
        final_max_residual = float(np.max(final_residuals))

        for stage, value in enumerate(max_history):
            rows.append({
                "seed": seed,
                "history_stage": stage,
                "maximum_residual": float(value),
            })

        # Zero-based history stage; includes any extra final stages
        # reported by SciPy, so it is not necessarily iteration count.
        ax.semilogy(
            np.arange(len(max_history)),
            max_history,
            marker=".",
            markersize=3,
            label=f"Seed {seed}",
        )

        print(f"\nSeed: {seed}")
        print(f"History entries: {len(max_history)}")
        print(f"Returned residual: {final_max_residual:.6e}")
        print(f"Meets tolerance: {final_max_residual <= TOLERANCE}")

        for warning in caught:
            print(f"Warning: {warning.message}")

    ax.axhline(
        TOLERANCE,
        color="black",
        linestyle="--",
        label="Requested tolerance",
    )

    ax.set_xlabel("Recorded residual-history stage")
    ax.set_ylabel("Maximum eigenpair residual norm")
    ax.set_title("CPU LOBPCG Convergence: Clustered Matrix")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()

    plot_path = OUTPUT_DIR / "lobpcg_clustered_convergence.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    csv_path = OUTPUT_DIR / "lobpcg_clustered_convergence.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "seed",
                "history_stage",
                "maximum_residual",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved plot: {plot_path}")
    print(f"Saved data: {csv_path}")


if __name__ == "__main__":
    main()
