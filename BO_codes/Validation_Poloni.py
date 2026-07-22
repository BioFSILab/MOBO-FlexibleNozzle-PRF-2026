# Poloni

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

# Poloni benchmark
BOUNDS = torch.tensor([[-np.pi, -np.pi], [ np.pi,  np.pi]], dtype=dtype, device=device)
BOUNDS_NORM = torch.zeros_like(BOUNDS)
BOUNDS_NORM[1] = 1.0

def poloni_min(x: torch.Tensor) -> torch.Tensor:
    A1 = 0.5*np.sin(1) - 2*np.cos(1) + np.sin(2) - 1.5*np.cos(2)
    A2 = 1.5*np.sin(1) - np.cos(1) + 2*np.sin(2) - 0.5*np.cos(2)
    x1, x2 = x[:, 0], x[:, 1]
    B1 = 0.5*torch.sin(x1) - 2*torch.cos(x1) + torch.sin(x2) - 1.5*torch.cos(x2)
    B2 = 1.5*torch.sin(x1) - torch.cos(x1) + 2*torch.sin(x2) - 0.5*torch.cos(x2)
    f1 = 1 + (A1 - B1)**2 + (A2 - B2)**2
    f2 = (x1 + 3)**2 + (x2 + 1)**2
    return torch.stack([f1, f2], dim=-1)

def poloni_max(x: torch.Tensor) -> torch.Tensor:
    return -poloni_min(x)

# TPF via dense sampling
n = 300
g1, g2 = torch.meshgrid(
    torch.linspace(-np.pi, np.pi, n, dtype=dtype, device=device),
    torch.linspace(-np.pi, np.pi, n, dtype=dtype, device=device),
    indexing="ij"
)
x_dense = torch.stack([g1.flatten(), g2.flatten()], dim=1)
f_dense_min = poloni_min(x_dense)
mask_true = is_non_dominated(-f_dense_min)
true_pareto_front = f_dense_min[mask_true]
true_pareto_max = -true_pareto_front

REF_POINT = true_pareto_max.min(dim=0).values - 0.05

true_hv = FastNondominatedPartitioning(
    ref_point=REF_POINT, Y=true_pareto_max
).compute_hypervolume().item()

print(f"True Pareto front: {mask_true.sum().item()} points")
print(f"True hypervolume:  {true_hv:.4f}")

N_INIT = 10
sampler = qmc.LatinHypercube(d=2, seed=42)
lhs_samples = sampler.random(n=N_INIT)
train_x = torch.tensor(
    qmc.scale(lhs_samples, l_bounds=[-np.pi, -np.pi],
                            u_bounds=[ np.pi,  np.pi]),
    dtype=dtype, device=device
)
train_obj = poloni_max(train_x)

# BO loop
N_ITER = 31
Q = 3

log_hv_diff_history = []
snapshots = {}

for iteration in range(N_ITER):
    total_evals = N_INIT + (iteration + 1) * Q
    print(f"=== BO Iteration {iteration + 1}  (total evals so far: {total_evals}) ===")

    train_x_norm = normalize(train_x, BOUNDS)

    # Fit one GP per objective
    models = ModelListGP(*[
        SingleTaskGP(train_x_norm, train_obj[..., i:i+1])
        for i in range(train_obj.shape[-1])
    ]).to(device)
    mll = SumMarginalLogLikelihood(likelihood=models.likelihood, model=models)
    models.train(); mll.train()
    fit_gpytorch_mll(mll)
    models.eval();  mll.eval()

    # Reference point: slightly worse than current worst observed
    partitioning = FastNondominatedPartitioning(ref_point=REF_POINT, Y=train_obj)

    # Acquisition function
    acq_func = qLogExpectedHypervolumeImprovement(
        model=models,
        ref_point=REF_POINT.tolist(),
        partitioning=partitioning,
    )

    # Optimise acquisition
    candidate_norm, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=BOUNDS_NORM,
        q=Q,
        num_restarts=10,
        raw_samples=256,
    )

    # Evaluate true objective and update training data
    candidate = unnormalize(candidate_norm, BOUNDS)
    new_obj   = poloni_max(candidate)
    train_x   = torch.cat([train_x,   candidate], dim=0)
    train_obj = torch.cat([train_obj, new_obj],   dim=0)

    # Hypervolume tracking
    pareto_mask_iter = is_non_dominated(train_obj)
    pareto_front_iter = train_obj[pareto_mask_iter]
    partitioning_iter = FastNondominatedPartitioning(
        ref_point=REF_POINT, Y=pareto_front_iter
    )
    approx_hv  = partitioning_iter.compute_hypervolume().item()
    hv_diff    = max(true_hv - approx_hv, 1e-10)
    log_hv_diff = torch.log10(torch.tensor(hv_diff)).item()
    log_hv_diff_history.append(log_hv_diff)
    print(f"  log10(HV diff): {log_hv_diff:.4f}")

    for budget in (100, 101):
        if budget not in snapshots and total_evals >= budget:
            mask = is_non_dominated(train_obj)
            snapshots[budget] = (-train_obj[mask]).cpu()

fig, ax = plt.subplots(1, 1, figsize=(7, 5), dpi=150)

# True Pareto front
ax.scatter(true_pareto_front[:, 0].cpu(), true_pareto_front[:, 1].cpu(),
           c="black", s=72, zorder=3, label="True Pareto Front")

# colors = {100: "#4393C3", 300: "#F4A460"}
colors = {100: "#4393C3"}
for budget, color in colors.items():
    pf = snapshots.get(budget)
    if pf is not None:
        ax.scatter(pf[:, 0], pf[:, 1], c=color, s=60,
                   edgecolors="white", linewidths=0.4, zorder=4,
                   label="MOBO Pareto Front")

ax.set_xlabel("$f_1$", fontsize=13)
ax.set_ylabel("$f_2$", fontsize=13)
# ax.set_title("(c) Poloni — Pareto Front", fontsize=12)
ax.legend(fontsize=10)
# ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("Validation_Poloni.png", dpi=1000)
plt.show()
print("\nFigure saved.")
plt.close()