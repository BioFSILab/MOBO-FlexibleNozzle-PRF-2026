# Tanaka

import warnings
warnings.filterwarnings('ignore')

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
print(f"Using device: {device}")

BOUNDS = torch.tensor([[0.0, 0.0],
                        [np.pi, np.pi]], dtype=dtype, device=device)
BOUNDS_NORM = torch.zeros_like(BOUNDS)
BOUNDS_NORM[1] = 1.0

# Objectives

def tanaka_min(x: torch.Tensor) -> torch.Tensor:
    x2d = x.view(-1, 2)
    return torch.stack([x2d[:, 0], x2d[:, 1]], dim=-1)

def tanaka_max(x: torch.Tensor) -> torch.Tensor:
    return -tanaka_min(x)

def tanaka_feasible_batch(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0], x[..., 1]
    g1 = -x1**2 - x2**2 + 1.0 + 0.1 * torch.cos(16.0 * torch.atan2(x1, x2))
    g2 = (x1 - 0.5)**2 + (x2 - 0.5)**2 - 0.5
    return (g1 <= 0) & (g2 <= 0)

def tanaka_feasible(x1, x2):
    g1 = -x1**2 - x2**2 + 1 + 0.1 * np.cos(16 * np.arctan2(x1, x2))
    g2 = (x1 - 0.5)**2 + (x2 - 0.5)**2 - 0.5
    return (g1 <= 0) and (g2 <= 0)

def g1_constraint(x_unit: torch.Tensor) -> torch.Tensor:
    x = unnormalize(x_unit, BOUNDS)
    x1, x2 = x[..., 0], x[..., 1]
    vals = x1**2 + x2**2 - 1.0 - 0.1 * torch.cos(16.0 * torch.atan2(x1, x2))
    return vals.min()

def g2_constraint(x_unit: torch.Tensor) -> torch.Tensor:
    x = unnormalize(x_unit, BOUNDS)
    x1, x2 = x[..., 0], x[..., 1]
    vals = 0.5 - (x1 - 0.5)**2 - (x2 - 0.5)**2
    return vals.min()

def sample_feasible_unit(n: int, gen: torch.Generator) -> torch.Tensor:
    collected, total = [], 0
    while total < n:
        pts = torch.rand((n * 5, 2), dtype=dtype, device=device, generator=gen)
        mask = tanaka_feasible_batch(unnormalize(pts, BOUNDS))
        feasible = pts[mask]
        collected.append(feasible)
        total += feasible.shape[0]
    return torch.cat(collected)[:n]

N_TRUE  = 1_000_000
rng_gpu = torch.Generator(device=device).manual_seed(0)

x_dense      = unnormalize(torch.rand((N_TRUE, 2), dtype=dtype, device=device,
                                       generator=rng_gpu), BOUNDS)
x_feasible   = x_dense[tanaka_feasible_batch(x_dense)]
print(f"Feasible points: {x_feasible.shape[0]} / {N_TRUE}")

f_dense_min       = tanaka_min(x_feasible)
mask_true         = is_non_dominated(-f_dense_min)
true_pareto_front = f_dense_min[mask_true]
true_pareto_max   = -true_pareto_front

REF_POINT = true_pareto_max.min(dim=0).values - 0.05

true_hv = FastNondominatedPartitioning(
    ref_point=REF_POINT, Y=true_pareto_max
).compute_hypervolume().item()
print(f"True Pareto front: {mask_true.sum().item()} points")
print(f"True hypervolume:  {true_hv:.4f}")

# LHS initialisation

N_INIT  = 25
sampler = qmc.LatinHypercube(d=2, seed=42)
lhs_scaled = qmc.scale(sampler.random(n=500),
                        l_bounds=[0.0, 0.0], u_bounds=[np.pi, np.pi])
feasible_lhs = [s for s in lhs_scaled if tanaka_feasible(s[0], s[1])]
train_x   = torch.tensor(np.array(feasible_lhs[:N_INIT]), dtype=dtype, device=device)
train_obj = tanaka_max(train_x)

# BO loop

N_ITER      = 25
Q           = 3
SEED_POOL   = 2048
TOP_K       = 40
N_RESTARTS  = 20
RAW_SAMPLES = 512

total_budget = N_INIT + N_ITER * Q

log_hv_diff_history = []
snapshots = {}

for iteration in range(N_ITER):
    total_evals = N_INIT + (iteration + 1) * Q
    n_pareto    = is_non_dominated(train_obj).sum().item()
    print(f"=== Iter {iteration + 1}  (evals: {total_evals},  Pareto pts: {n_pareto}) ===")

    train_x_norm = normalize(train_x, BOUNDS)
    models = ModelListGP(*[
        SingleTaskGP(train_x_norm, train_obj[..., i:i+1])
        for i in range(2)
    ]).to(device)
    mll = SumMarginalLogLikelihood(likelihood=models.likelihood, model=models)
    models.train(); mll.train()
    fit_gpytorch_mll(mll)
    models.eval();  mll.eval()

    partitioning = FastNondominatedPartitioning(ref_point=REF_POINT, Y=train_obj)
    acq_func = qLogExpectedHypervolumeImprovement(
        model=models,
        ref_point=REF_POINT.tolist(),
        partitioning=partitioning,
    )

    seeds_unit  = sample_feasible_unit(SEED_POOL, rng_gpu)
    seeds_4eval = seeds_unit.unsqueeze(1)

    chunk = 256
    with torch.no_grad():
        acq_vals = torch.cat([
            acq_func(seeds_4eval[i:i + chunk])
            for i in range(0, SEED_POOL, chunk)
        ])

    top_idx  = torch.topk(acq_vals, k=TOP_K).indices
    batch_ic = seeds_unit[top_idx].unsqueeze(1).expand(-1, Q, -1).clone()

    candidate_norm, _ = optimize_acqf(
        acq_function=acq_func,
        bounds=BOUNDS_NORM,
        q=Q,
        num_restarts=N_RESTARTS,
        raw_samples=RAW_SAMPLES,
        batch_initial_conditions=batch_ic,
        nonlinear_inequality_constraints=[
            (g1_constraint, False),
            (g2_constraint, False),
        ],
    )

    candidates = unnormalize(candidate_norm.detach(), BOUNDS)
    feas = tanaka_feasible_batch(candidates)

    if feas.any():
        good      = candidates[feas]
        new_obj   = tanaka_max(good)
        train_x   = torch.cat([train_x,   good],    dim=0)
        train_obj = torch.cat([train_obj, new_obj], dim=0)
    else:
        fb      = unnormalize(sample_feasible_unit(1, rng_gpu), BOUNDS)
        train_x   = torch.cat([train_x,   fb],              dim=0)
        train_obj = torch.cat([train_obj, tanaka_max(fb)],  dim=0)

    pf_iter   = train_obj[is_non_dominated(train_obj)]
    approx_hv = FastNondominatedPartitioning(
        ref_point=REF_POINT, Y=pf_iter
    ).compute_hypervolume().item()
    hv_diff     = max(true_hv - approx_hv, 1e-10)
    log_hv_diff = torch.log10(torch.tensor(hv_diff)).item()
    log_hv_diff_history.append(log_hv_diff)
    print(f"  log10(HV diff): {log_hv_diff:.4f}")

    if total_budget not in snapshots and total_evals >= total_budget:
        mask = is_non_dominated(train_obj)
        snapshots[total_budget] = (-train_obj[mask]).cpu()

# Final Pareto front
pareto_mask = is_non_dominated(train_obj)
pareto_x    = train_x[pareto_mask]
pareto_obj  = train_obj[pareto_mask]

print(f"\nFinal Pareto front: {pareto_mask.sum().item()} points")
for i in range(pareto_x.shape[0]):
    xv = pareto_x[i].cpu().numpy()
    fv = (-pareto_obj[i]).cpu().numpy()
    print(f"  x1={xv[0]:.4f}  x2={xv[1]:.4f}  f1={fv[0]:.4f}  f2={fv[1]:.4f}")


# Plot
fig, ax = plt.subplots(1, 1, figsize=(7, 5), dpi=150)

ax.scatter(true_pareto_front[:, 0].cpu(), true_pareto_front[:, 1].cpu(),
           c="black", s=72, zorder=3, label="True Pareto Front")

pf = snapshots.get(total_budget)
if pf is not None:
    ax.scatter(pf[:, 0], pf[:, 1], c="#4393C3", s=60,
               edgecolors="white", linewidths=0.4, zorder=4,
               label="MOBO Pareto Front")

ax.set_xlabel("$f_1$", fontsize=13)
ax.set_ylabel("$f_2$", fontsize=13)
# ax.set_title("(d) Tanaka — Pareto Front", fontsize=12)
ax.legend(fontsize=10)
ax.set_xlim(-0.02, 1.2)
ax.set_ylim(-0.02, 1.2)
# ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("Validation_Tanaka.png", dpi=1000)
plt.show()
print("\nFigure saved.")
plt.close()