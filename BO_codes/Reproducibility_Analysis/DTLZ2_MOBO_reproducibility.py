
# DTLZ2 MOBO REPRODUCIBILITY ANALYSIS
# n = 6, M = 2
# 30 Independent Runs

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


import numpy as np
import torch
import matplotlib.pyplot as plt
import glob
import os

from botorch.models import SingleTaskGP, ModelListGP
from botorch.acquisition.multi_objective.logei import (
    qLogExpectedHypervolumeImprovement
)
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.box_decompositions.non_dominated import (
    FastNondominatedPartitioning
)
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from scipy.stats import qmc


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dtype = torch.double


# Parameters

N_RUNS = 30
SEEDS = list(range(N_RUNS))
N_DIM = 6
N_TRUE = 10_000
N_INIT = 10
N_ITER = 31
Q = 3
OUTPUT_DIR = "DTLZ2_Reproducibility"
os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

# Random seed control
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


BOUNDS = torch.tensor(
    [
        [0.0] * N_DIM,
        [1.0] * N_DIM
    ],
    dtype=dtype,
    device=device
)

BOUNDS_NORM = torch.zeros_like(BOUNDS)

BOUNDS_NORM[1] = 1.0


# DTLZ2 Objective Function
def g_dtlz2(x_m):

    return torch.sum(
        (x_m - 0.5) ** 2,
        dim=-1
    )


def dtlz2_min(x):

    g = g_dtlz2(
        x[:, 1:]
    )

    f1 = (
        (1 + g)
        * torch.cos(x[:, 0] * np.pi / 2)
    )

    f2 = (
        (1 + g)
        * torch.sin(x[:, 0] * np.pi / 2)
    )

    return torch.stack(
        [f1, f2],
        dim=-1
    )


def dtlz2_max(x):

    return -dtlz2_min(x)

# True Pareto Front Generation

def true_pareto_front():

    x1 = torch.linspace(
        0.0,
        1.0,
        N_TRUE,
        dtype=dtype,
        device=device
    )

    x_dense = torch.full(
        (N_TRUE, N_DIM),
        0.5,
        dtype=dtype,
        device=device
    )

    x_dense[:, 0] = x1

    f_dense_min = dtlz2_min(
        x_dense
    )

    mask = is_non_dominated(
        -f_dense_min
    )

    return f_dense_min[mask]


# True Hypervolume

PF_TRUE = true_pareto_front()

PF_TRUE_MAX = -PF_TRUE

REF_POINT = (
    PF_TRUE_MAX.min(dim=0).values - 0.05
)

TRUE_HV = FastNondominatedPartitioning(
    ref_point=REF_POINT,
    Y=PF_TRUE_MAX
).compute_hypervolume().item()


print(
    f"True Pareto points: {PF_TRUE.shape[0]}"
)

print(
    f"Reference hypervolume: {TRUE_HV:.6f}"
)


# Run MOBO for a given seed

def run_mobo(seed):

    set_seed(seed)

    print(
        f"\nRunning seed {seed}"
    )

    # lhs initialization
    sampler = qmc.LatinHypercube(
        d=N_DIM,
        seed=seed
    )

    lhs_samples = sampler.random(
        n=N_INIT
    )

    train_x = torch.tensor(
        qmc.scale(
            lhs_samples,
            l_bounds=BOUNDS[0].cpu().numpy(),
            u_bounds=BOUNDS[1].cpu().numpy()
        ),
        dtype=dtype,
        device=device
    )

    train_obj = dtlz2_max(
        train_x
    )

    # Record the hypervolume metric at each iteration.
    hv_history = []

    # Record the hypervolume itself.
    approx_hv_history = []

    # Record the Pareto front at 100 evaluations.
    pareto_100 = None


    initial_mask = is_non_dominated(
        train_obj
    )

    initial_partition = FastNondominatedPartitioning(
        ref_point=REF_POINT,
        Y=train_obj[initial_mask]
    )

    initial_hv = (
        initial_partition
        .compute_hypervolume()
        .item()
    )

    initial_diff = max(
        TRUE_HV - initial_hv,
        1e-10
    )


    for iteration in range(N_ITER):

        total_evals = (
            N_INIT
            + (iteration + 1) * Q
        )

        print(
            f"Seed {seed:02d} | "
            f"Iteration {iteration + 1:02d}/{N_ITER} | "
            f"Evaluations {total_evals}"
        )

        train_x_norm = normalize(
            train_x,
            BOUNDS
        )

        # Fit GP models

        models = ModelListGP(
            *[
                SingleTaskGP(
                    train_x_norm,
                    train_obj[:, i:i + 1]
                )
                for i in range(2)
            ]
        ).to(device)

        mll = SumMarginalLogLikelihood(
            likelihood=models.likelihood,
            model=models
        )

        models.train()

        fit_gpytorch_mll(mll)

        models.eval()


        partitioning = FastNondominatedPartitioning(
            ref_point=REF_POINT,
            Y=train_obj
        )


        # Acquisition function: qLogExpectedHypervolumeImprovement
        acq_func = qLogExpectedHypervolumeImprovement(
            model=models,
            ref_point=REF_POINT.tolist(),
            partitioning=partitioning
        )

        candidate_norm, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=BOUNDS_NORM,
            q=Q,
            num_restarts=10,
            raw_samples=256
        )

        candidate = unnormalize(
            candidate_norm,
            BOUNDS
        )

        new_obj = dtlz2_max(
            candidate
        )

        train_x = torch.cat(
            [train_x, candidate],
            dim=0
        )

        train_obj = torch.cat(
            [train_obj, new_obj],
            dim=0
        )

        pareto_mask = is_non_dominated(
            train_obj
        )

        pareto_obj = train_obj[
            pareto_mask
        ]

        partitioning_iter = FastNondominatedPartitioning(
            ref_point=REF_POINT,
            Y=pareto_obj
        )

        approx_hv = (
            partitioning_iter
            .compute_hypervolume()
            .item()
        )

        hv_diff = max(
            TRUE_HV - approx_hv,
            1e-10
        )

        log_hv_diff = np.log10(
            hv_diff
        )

        approx_hv_history.append(
            approx_hv
        )

        hv_history.append(
            log_hv_diff
        )

        if total_evals >= 100 and pareto_100 is None:

            pareto_100 = (
                -pareto_obj
            ).detach().cpu().numpy()


    # Final Pareto front and hypervolume
    final_mask = is_non_dominated(
        train_obj
    )

    final_pf = (
        -train_obj[final_mask]
    ).detach().cpu().numpy()

    return {
        "seed": seed,
        "hv_history": np.array(hv_history),
        "approx_hv_history": np.array(approx_hv_history),
        "final_hv": approx_hv_history[-1],
        "final_log_hv_diff": hv_history[-1],
        "pareto_100": pareto_100,
        "final_pf": final_pf
    }


all_results = []

for seed in SEEDS:

    result = run_mobo(
        seed
    )

    all_results.append(
        result
    )


#  Results 
results_matrix = np.vstack(
    [
        result["hv_history"]
        for result in all_results
    ]
)

approx_hv_matrix = np.vstack(
    [
        result["approx_hv_history"]
        for result in all_results
    ]
)

final_log_diffs = np.array(
    [
        result["final_log_hv_diff"]
        for result in all_results
    ]
)

final_hvs = np.array(
    [
        result["final_hv"]
        for result in all_results
    ]
)

mean_history = np.mean(
    results_matrix,
    axis=0
)

std_history = np.std(
    results_matrix,
    axis=0,
    ddof=1
)

median_history = np.median(
    results_matrix,
    axis=0
)

# Number of evaluations after each completed BO iteration.
evaluation_counts = (
    N_INIT
    + Q * np.arange(1, N_ITER + 1)
)


# Save raw data
np.savez_compressed(
    os.path.join(
        OUTPUT_DIR,
        "DTLZ2_reproducibility_results.npz"
    ),
    seeds=np.array(SEEDS),
    evaluation_counts=evaluation_counts,
    hv_history=results_matrix,
    approx_hv_history=approx_hv_matrix,
    final_log_hv_diffs=final_log_diffs,
    final_hvs=final_hvs
)

np.save(
    os.path.join(
        OUTPUT_DIR,
        "DTLZ2_final_pareto_fronts.npy"
    ),
    np.array(
        [
            result["final_pf"]
            for result in all_results
        ],
        dtype=object
    ),
    allow_pickle=True
)

