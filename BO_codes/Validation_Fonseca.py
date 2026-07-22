# Fonseca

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

INV_SQRT3 = 1.0 / np.sqrt(3)
PAD = 0.1
BOUNDS = torch.tensor(
    [[-INV_SQRT3 - PAD, -INV_SQRT3 - PAD, -INV_SQRT3 - PAD],
     [ INV_SQRT3 + PAD,  INV_SQRT3 + PAD,  INV_SQRT3 + PAD]],
    dtype=dtype, device=device
)
BOUNDS_NORM = torch.zeros_like(BOUNDS)
BOUNDS_NORM[1] = 1.0

def fonseca_min(x: torch.Tensor) -> torch.Tensor:
    f1 = 1 - torch.exp(-((x[:, 0] - INV_SQRT3)**2 +
                          (x[:, 1] - INV_SQRT3)**2 +
                          (x[:, 2] - INV_SQRT3)**2))
    f2 = 1 - torch.exp(-((x[:, 0] + INV_SQRT3)**2 +
                          (x[:, 1] + INV_SQRT3)**2 +
                          (x[:, 2] + INV_SQRT3)**2))
    return torch.stack([f1, f2], dim=-1)

def fonseca_max(x: torch.Tensor) -> torch.Tensor:
    return -fonseca_min(x)

N_TRUE = 10_000
t = torch.linspace(-INV_SQRT3, INV_SQRT3, N_TRUE, dtype=dtype, device=device)
x_dense = t.unsqueeze(-1).expand(-1, 3)
f_dense_min = fonseca_min(x_dense)
mask_true = is_non_dominated(-f_dense_min)
true_pareto_front = f_dense_min[mask_true]
true_pareto_max   = -true_pareto_front

REF_POINT = true_pareto_max.min(dim=0).values - 0.05

true_hv = FastNondominatedPartitioning(
    ref_point=REF_POINT, Y=true_pareto_max
).compute_hypervolume().item()
print(f"True Pareto front: {mask_true.sum().item()} points")
print(f"True hypervolume:  {true_hv:.4f}")

N_INIT = 10
sampler = qmc.LatinHypercube(d=3, seed=42)
lhs_samples = sampler.random(n=N_INIT)
train_x = torch.tensor(
    qmc.scale(lhs_samples,
              l_bounds=BOUNDS[0].cpu().numpy(),
              u_bounds=BOUNDS[1].cpu().numpy()),
    dtype=dtype, device=device
)
train_obj = fonseca_max(train_x)

N_ITER = 31
Q      = 3

log_hv_diff_history = []
snapshots = {}

for iteration in range(N_ITER):
    total_evals = N_INIT + (iteration + 1) * Q
    print(f"Iter {iteration+1:3d}  total evals={total_evals:4d}", end="  ")

    train_x_norm = normalize(train_x, BOUNDS)

    models = ModelListGP(*[
        SingleTaskGP(train_x_norm, train_obj[..., i:i+1])
        for i in range(train_obj.shape[-1])
    ]).to(device)
    mll = SumMarginalLogLikelihood(likelihood=models.likelihood, model=models)
    models.train(); mll.train()
    fit_gpytorch_mll(mll)
    models.eval(); mll.eval()

    partitioning = FastNondominatedPartitioning(ref_point=REF_POINT, Y=train_obj)
    acq_func = qLogExpectedHypervolumeImprovement(
        model=models,
        ref_point=REF_POINT.tolist(),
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
    new_obj   = fonseca_max(candidate)
    train_x   = torch.cat([train_x,   candidate], dim=0)
    train_obj = torch.cat([train_obj, new_obj],   dim=0)

    pareto_mask_iter  = is_non_dominated(train_obj)
    pareto_front_iter = train_obj[pareto_mask_iter]
    partitioning_iter = FastNondominatedPartitioning(
        ref_point=REF_POINT, Y=pareto_front_iter
    )
    approx_hv   = partitioning_iter.compute_hypervolume().item()
    hv_diff     = max(true_hv - approx_hv, 1e-10)
    log_hv_diff = torch.log10(torch.tensor(hv_diff)).item()
    log_hv_diff_history.append(log_hv_diff)
    print(f"log10(HV diff)={log_hv_diff:.4f}")

    for budget in (100, 101):
        if budget not in snapshots and total_evals >= budget:
            mask = is_non_dominated(train_obj)
            snapshots[budget] = (-train_obj[mask]).cpu()

# Plot
fig, ax = plt.subplots(1, 1, figsize=(7, 5), dpi=150)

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
# ax.set_title("(b) Fonseca — Pareto Front", fontsize=12)
ax.legend(fontsize=10)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
# ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Validation_Fonseca.png", dpi=1000)
plt.show()
plt.close()