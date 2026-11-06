# ZDT1-2 MOBO REPRODUCIBILITY ANALYSIS
# n = 6, M = 2
# 30 Independent Runs

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.stats import qmc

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


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

dtype = torch.double

N_DIM = 6

BOUNDS = torch.tensor(
    [[0.0] * N_DIM,
     [1.0] * N_DIM],
    dtype=dtype,
    device=device
)

BOUNDS_NORM = torch.zeros_like(BOUNDS)
BOUNDS_NORM[1] = 1.0


# Parameters

N_INIT = 10
N_ITER = 31
Q = 3
TOTAL_EVALS = N_INIT + N_ITER * Q
N_RUNS = 30
SEEDS = list(range(N_RUNS))
N_TRUE = 10_000


# Problem Definition
def g_zdt(x_rest: torch.Tensor) -> torch.Tensor:
    """
    ZDT g function.

    x_rest contains x_2,...,x_n.
    """
    n_rest = x_rest.shape[-1]

    return (
        1.0
        + 9.0 * torch.sum(x_rest, dim=-1) / n_rest
    )


def zdt1_min(x: torch.Tensor) -> torch.Tensor:
    """
    ZDT1 minimization problem.
    """
    f1 = x[:, 0]

    g = g_zdt(x[:, 1:])

    f2 = g * (
        1.0 - torch.sqrt(f1 / g)
    )

    return torch.stack([f1, f2], dim=-1)


def zdt2_min(x: torch.Tensor) -> torch.Tensor:
    """
    ZDT2 minimization problem.
    """
    f1 = x[:, 0]

    g = g_zdt(x[:, 1:])

    f2 = g * (
        1.0 - (f1 / g) ** 2
    )

    return torch.stack([f1, f2], dim=-1)



PROBLEMS = {
    "ZDT1": zdt1_min,
    "ZDT2": zdt2_min,
}


# Random seed control

def set_seed(seed: int):
    """
    Set all relevant random seeds.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# True Pareto Front Generation

def true_pareto_front(min_fn):
    """
    Generate a dense approximation of the analytical Pareto front.

    For ZDT1 and ZDT2:
        x_2 = ... = x_n = 0

    so g(x) = 1.

    """

    x1 = torch.linspace(
        0.0,
        1.0,
        N_TRUE,
        dtype=dtype,
        device=device
    )

    x_dense = torch.zeros(
        (N_TRUE, N_DIM),
        dtype=dtype,
        device=device
    )

    x_dense[:, 0] = x1

    f_dense_min = min_fn(x_dense)

    # Convert minimization to maximization
    f_dense_max = -f_dense_min

    mask_true = is_non_dominated(f_dense_max)

    return f_dense_min[mask_true]


# Run MOBO for a given seed

def run_single(seed, name, min_fn, true_hv, ref_point):

    set_seed(seed)

    print(
        f"    Seed {seed + 1:02d}/{N_RUNS}",
        end=": "
    )

    def max_fn(x):
        return -min_fn(x)

    #  LHS 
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

    train_obj = max_fn(train_x)

    log_hv_diff_history = []

    eval_history = []


    for iteration in range(N_ITER):

        total_evals = (
            N_INIT
            + (iteration + 1) * Q
        )


        train_x_norm = normalize(
            train_x,
            BOUNDS
        )

        
        # Independent GP for each objective
        

        models = ModelListGP(
            *[
                SingleTaskGP(
                    train_x_norm,
                    train_obj[..., i:i + 1]
                )
                for i in range(train_obj.shape[-1])
            ]
        ).to(device)

        
        # Marginal log likelihood
        

        mll = SumMarginalLogLikelihood(
            likelihood=models.likelihood,
            model=models
        )

        models.train()
        mll.train()

        fit_gpytorch_mll(mll)

        models.eval()
        mll.eval()

        
        # Current Pareto partition
        partitioning = FastNondominatedPartitioning(
            ref_point=ref_point,
            Y=train_obj
        )

        
        # qLogEHVI
        acq_func = qLogExpectedHypervolumeImprovement(
            model=models,
            ref_point=ref_point.tolist(),
            partitioning=partitioning
        )

        
        # Optimize acquisition function
        candidate_norm, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=BOUNDS_NORM,
            q=Q,
            num_restarts=10,
            raw_samples=256,
        )

        candidate = unnormalize(
            candidate_norm,
            BOUNDS
        )

        
        # Evaluate new point
        new_obj = max_fn(candidate)

        train_x = torch.cat(
            [train_x, candidate],
            dim=0
        )

        train_obj = torch.cat(
            [train_obj, new_obj],
            dim=0
        )

        
        # Current Pareto set
        pareto_mask = is_non_dominated(
            train_obj
        )

        pareto_front = train_obj[
            pareto_mask
        ]

        
        # Current hypervolume
        partitioning_iter = (
            FastNondominatedPartitioning(
                ref_point=ref_point,
                Y=pareto_front
            )
        )

        approx_hv = (
            partitioning_iter
            .compute_hypervolume()
            .item()
        )

        
        # HV error
        hv_diff = max(
            true_hv - approx_hv,
            1e-12
        )

        log_hv_diff = np.log10(
            hv_diff
        )

        log_hv_diff_history.append(
            log_hv_diff
        )

        eval_history.append(
            total_evals
        )

    final_mask = is_non_dominated(
        train_obj
    )

    final_pf_max = train_obj[
        final_mask
    ]

    final_pf_min = (
        -final_pf_max
    ).detach().cpu().numpy()

    final_log_hv_diff = (
        log_hv_diff_history[-1]
    )

    print(
        f"final log10(HV diff) = "
        f"{final_log_hv_diff:.4f}"
    )

    return {
        "seed": seed,
        "evals": np.array(eval_history),
        "log_hv_diff": np.array(
            log_hv_diff_history
        ),
        "final_log_hv_diff":
            final_log_hv_diff,
        "final_pf":
            final_pf_min,
    }


# Run reproducibility experiments for one problem

def run_reproducibility(name, min_fn):

    print("\n")
    print("=" * 70)
    print(f"{name} reproducibility")
    print("=" * 70)

    pf_min = true_pareto_front(
        min_fn
    )

    pf_max = -pf_min

    # Reference point must be worse than
    # all Pareto-optimal points in max space.
    ref_point = (
        pf_max.min(dim=0).values
        - 0.05
    )

    true_hv = (
        FastNondominatedPartitioning(
            ref_point=ref_point,
            Y=pf_max
        )
        .compute_hypervolume()
        .item()
    )

    print(
        f"True Pareto front: "
        f"{pf_min.shape[0]} points"
    )

    print(
        f"True hypervolume: "
        f"{true_hv:.6f}"
    )

    all_results = []

    for seed in SEEDS:

        result = run_single(
            seed=seed,
            name=name,
            min_fn=min_fn,
            true_hv=true_hv,
            ref_point=ref_point
        )

        all_results.append(
            result
        )
    hv_histories = np.array([
        r["log_hv_diff"]
        for r in all_results
    ])

    final_scores = np.array([
        r["final_log_hv_diff"]
        for r in all_results
    ])

    evals = all_results[0]["evals"]

    mean_history = np.mean(
        hv_histories,
        axis=0
    )

    std_history = np.std(
        hv_histories,
        axis=0,
        ddof=1
    )

    mean_final = np.mean(
        final_scores
    )

    std_final = np.std(
        final_scores,
        ddof=1
    )

    median_final = np.median(
        final_scores
    )

    print("\n")
    print(
        f"{name} final performance:"
    )

    print(
        f"Mean   = {mean_final:.6f}"
    )

    print(
        f"Std    = {std_final:.6f}"
    )

    print(
        f"Median = {median_final:.6f}"
    )

    # Output directory

    output_dir = (
        f"ZDT_Reproducibility_{name}"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    

    # Save numerical results

    np.savez(
        os.path.join(
            output_dir,
            f"{name}_reproducibility_results.npz"
        ),
        seeds=np.array(SEEDS),
        evaluations=evals,
        hv_histories=hv_histories,
        final_scores=final_scores,
        mean_history=mean_history,
        std_history=std_history,
        true_hv=np.array(true_hv),
    )

    # Save final Pareto fronts
    np.save(
        os.path.join(
            output_dir,
            f"{name}_final_pareto_fronts.npy"
        ),
        np.array(
            [
                r["final_pf"]
                for r in all_results
            ],
            dtype=object
        ),
        allow_pickle=True
    )

    return {
        "true_hv": true_hv,
        "pf_min": pf_min.cpu().numpy(),
        "evals": evals,
        "hv_histories": hv_histories,
        "final_scores": final_scores,
        "mean_history": mean_history,
        "std_history": std_history,
        "all_results": all_results,
    }



if __name__ == "__main__":

    results = {}

    for name, fn in PROBLEMS.items():

        results[name] = run_reproducibility(
            name=name,
            min_fn=fn
        )

    print("\n")
    print("=" * 70)
    print("OVERALL REPRODUCIBILITY SUMMARY")
    print("=" * 70)

    for name in PROBLEMS.keys():
        scores = results[name][
            "final_scores"
        ]

        print(
            f"\n{name}:"
        )

        print(
            f"  Mean final log10(HV diff): "
            f"{np.mean(scores):.6f}"
        )

        print(
            f"  SD final log10(HV diff):   "
            f"{np.std(scores, ddof=1):.6f}"
        )

        print(
            f"  Best:  "
            f"{np.min(scores):.6f}"
        )

        print(
            f"  Worst: "
            f"{np.max(scores):.6f}"
        )