import numpy as np
import torch
import matplotlib.pyplot as plt
from botorch.models import SingleTaskGP, ModelListGP
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from botorch.utils.transforms import normalize, unnormalize
from gpytorch.mlls import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from scipy.stats import qmc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype  = torch.double

# Problem setup: n = 6 decision variables, M = 2 objectives
N_DIM = 6
BOUNDS = torch.tensor([[0.0] * N_DIM, [1.0] * N_DIM], dtype=dtype, device=device)
BOUNDS_NORM = torch.zeros_like(BOUNDS)
BOUNDS_NORM[1] = 1.0


def g_dtlz2(x_m: torch.Tensor) -> torch.Tensor:
    return torch.sum((x_m - 0.5) ** 2, dim=-1)


def dtlz2_min(x: torch.Tensor) -> torch.Tensor:
    g = g_dtlz2(x[:, 1:])
    f1 = (1 + g) * torch.cos(x[:, 0] * np.pi / 2)
    f2 = (1 + g) * torch.sin(x[:, 0] * np.pi / 2)
    return torch.stack([f1, f2], dim=-1)


def g_zdt(x_rest: torch.Tensor) -> torch.Tensor:
    n_rest = x_rest.shape[-1]
    return 1.0 + 9.0 * torch.sum(x_rest, dim=-1) / n_rest


def zdt1_min(x: torch.Tensor) -> torch.Tensor:
    f1 = x[:, 0]
    g = g_zdt(x[:, 1:])
    f2 = g * (1 - torch.sqrt(f1 / g))
    return torch.stack([f1, f2], dim=-1)


def zdt2_min(x: torch.Tensor) -> torch.Tensor:
    f1 = x[:, 0]
    g = g_zdt(x[:, 1:])
    f2 = g * (1 - (f1 / g) ** 2)
    return torch.stack([f1, f2], dim=-1)

PROBLEMS = {
    "DTLZ2": (dtlz2_min, 0.5),
}

N_TRUE  = 10_000
N_INIT  = 10
N_ITER  = 31
Q       = 3
SEEDS   = [42, 79, 123]
SEED_STYLES = {
    42:  dict(color="#4393C3", marker="o", label="Seed 42"),
    79: dict(color="#74C476", marker="d", label="Seed 79"),
    123: dict(color="#F4A460", marker="^", label="Seed 123"),
}


def true_pareto_front(min_fn, rest_value: float):
    x1 = torch.linspace(0.0, 1.0, N_TRUE, dtype=dtype, device=device)
    x_dense = torch.full((N_TRUE, N_DIM), rest_value, dtype=dtype, device=device)
    x_dense[:, 0] = x1
    f_dense_min = min_fn(x_dense)
    mask_true = is_non_dominated(-f_dense_min)
    return f_dense_min[mask_true]


def run_single_seed(min_fn, ref_point, true_hv, seed: int):
    print(f"  -- seed {seed} --")

    def max_fn(x):
        return -min_fn(x)

    sampler = qmc.LatinHypercube(d=N_DIM, seed=seed)
    lhs_samples = sampler.random(n=N_INIT)
    train_x = torch.tensor(
        qmc.scale(lhs_samples,
                  l_bounds=BOUNDS[0].cpu().numpy(),
                  u_bounds=BOUNDS[1].cpu().numpy()),
        dtype=dtype, device=device
    )
    train_obj = max_fn(train_x)

    log_hv_diff_history = []

    for iteration in range(N_ITER):
        total_evals = N_INIT + (iteration + 1) * Q

        train_x_norm = normalize(train_x, BOUNDS)

        models = ModelListGP(*[
            SingleTaskGP(train_x_norm, train_obj[..., i:i+1])
            for i in range(train_obj.shape[-1])
        ]).to(device)
        mll = SumMarginalLogLikelihood(likelihood=models.likelihood, model=models)
        models.train(); mll.train()
        fit_gpytorch_mll(mll)
        models.eval(); mll.eval()

        partitioning = FastNondominatedPartitioning(ref_point=ref_point, Y=train_obj)
        acq_func = qLogExpectedHypervolumeImprovement(
            model=models,
            ref_point=ref_point.tolist(),
            partitioning=partitioning,
        )

        candidate_norm, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=BOUNDS_NORM,
            q=Q,
            num_restarts=10,
            raw_samples=256,
        )

        candidate = unnormalize(candidate_norm, BOUNDS)
        new_obj   = max_fn(candidate)
        train_x   = torch.cat([train_x,   candidate], dim=0)
        train_obj = torch.cat([train_obj, new_obj],   dim=0)

        pareto_mask_iter  = is_non_dominated(train_obj)
        pareto_front_iter = train_obj[pareto_mask_iter]
        partitioning_iter = FastNondominatedPartitioning(
            ref_point=ref_point, Y=pareto_front_iter
        )
        approx_hv   = partitioning_iter.compute_hypervolume().item()
        hv_diff     = max(true_hv - approx_hv, 1e-10)
        log_hv_diff = torch.log10(torch.tensor(hv_diff)).item()
        log_hv_diff_history.append(log_hv_diff)
        print(f"    Iter {iteration+1:3d}  total evals={total_evals:4d}  "
              f"log10(HV diff)={log_hv_diff:.4f}")

    final_mask = is_non_dominated(train_obj)
    final_front_min = (-train_obj[final_mask]).cpu()
    return final_front_min, log_hv_diff_history


def run_problem(name: str, min_fn, rest_value: float):
    print(f"\n===== {name} (n={N_DIM}) =====")

    pf_min = true_pareto_front(min_fn, rest_value)
    true_pareto_max = -pf_min
    ref_point = true_pareto_max.min(dim=0).values - 0.05
    true_hv = FastNondominatedPartitioning(
        ref_point=ref_point, Y=true_pareto_max
    ).compute_hypervolume().item()
    print(f"True Pareto front: {pf_min.shape[0]} points")
    print(f"True hypervolume:  {true_hv:.4f}")

    seed_fronts = {}
    seed_histories = {}
    for seed in SEEDS:
        final_front, history = run_single_seed(min_fn, ref_point, true_hv, seed)
        seed_fronts[seed] = final_front
        seed_histories[seed] = history

    fig, ax = plt.subplots(1, 1, figsize=(7, 5), dpi=150)

    ax.scatter(pf_min[:, 0].cpu(), pf_min[:, 1].cpu(),
               c="black", s=10, zorder=3, label="True Pareto Front")

    for seed in SEEDS:
        style = SEED_STYLES[seed]
        pf = seed_fronts[seed]
        ax.scatter(pf[:, 0], pf[:, 1],
                   c=style["color"], marker=style["marker"], s=60,
                   edgecolors="white", linewidths=0.4, zorder=4,
                   label=f"MOBO Pareto Front ({style['label']})")

    ax.set_xlabel("$f_1$", fontsize=13)
    ax.set_ylabel("$f_2$", fontsize=13)
    ax.set_title(f"{name} (n={N_DIM}) — Pareto Front", fontsize=12)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f"Validation_{name}_multiseed.png", dpi=1000)
    plt.show()
    plt.close()

    return seed_histories


if __name__ == "__main__":
    fn, rest_value = PROBLEMS["DTLZ2"]
    run_problem("DTLZ2", fn, rest_value)
