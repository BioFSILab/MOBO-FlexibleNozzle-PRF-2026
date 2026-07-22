import torch
import pandas as pd
import numpy as np

from botorch.models import SingleTaskGP, ModelListGP
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.optim import optimize_acqf
from botorch.utils.multi_objective.pareto import is_non_dominated
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from gpytorch.mlls import SumMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll


# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dtype = torch.double

bounds = torch.tensor([
    [3.0, 5.0, 7.0, -3.0, -3.0, -3.0],   # lower (x1, x2, x3, y1, y2, y3)
    [13.0, 26.0, 40.0, 3.0, 3.0, 3.0]    # upper (x1, x2, x3, y1, y2, y3)
], device=device, dtype=dtype)

# Load simulation data
df = pd.read_csv("rigid_designs.csv") # replace with flexible or rigid CSV file

train_x = torch.tensor(df[["x1", "x2", "x3", "y1", "y2", "y3"]].values, dtype=dtype, device=device)
impulse = torch.tensor(df["impulse"].values, dtype=dtype, device=device).unsqueeze(-1)
energy = torch.tensor(df["energy"].values, dtype=dtype, device=device).unsqueeze(-1)

# Convert to maximization form (BoTorch convention)
train_obj = torch.cat([impulse, -energy], dim=-1)

# Fit GPs
models = ModelListGP(
    SingleTaskGP(train_x, train_obj[..., [0]]),
    SingleTaskGP(train_x, train_obj[..., [1]])
).to(device)

mll = SumMarginalLogLikelihood(models.likelihood, models)

# Train the models
models.train()
mll.train()
fit_gpytorch_mll(mll)
models.eval()
mll.eval()

# Verify GP predictions vs simulation data
with torch.no_grad():

    pred_impulse = models.models[0].posterior(train_x)
    pred_energy = models.models[1].posterior(train_x)
    
    mean_impulse = pred_impulse.mean.cpu().numpy().flatten()
    std_impulse = pred_impulse.stddev.cpu().numpy().flatten()
    mean_energy = pred_energy.mean.cpu().numpy().flatten()
    std_energy = pred_energy.stddev.cpu().numpy().flatten()

# Impulse (pred vs true)
plt.figure(figsize=(6, 5), dpi=300)
plt.errorbar(df["impulse"], mean_impulse, yerr=std_impulse, fmt='o', alpha=0.7, label="GP mean ± σ")
plt.plot([df["impulse"].min(), df["impulse"].max()],
         [df["impulse"].min(), df["impulse"].max()],
         'r--', label="Ideal prediction")
plt.xlabel("Simulation Impulse")
plt.ylabel("GP Predicted Impulse")
plt.legend()
plt.grid(True)
# plt.tight_layout()
# plt.show()
plt.savefig("GP_Impulse_Prediction.png", dpi=300, bbox_inches='tight', transparent=True)

# Energy (pred vs true)
plt.figure(figsize=(6, 5), dpi=300)
plt.errorbar(df["energy"], -mean_energy, yerr=std_energy, fmt='o', alpha=0.7, label="GP mean ± σ")
plt.plot([df["energy"].min(), df["energy"].max()],
         [df["energy"].min(), df["energy"].max()],
         'r--', label="Ideal prediction")
plt.xlabel("Simulation Energy")
plt.ylabel("GP Predicted Energy")
plt.legend()
plt.grid(True)
# plt.tight_layout()
# plt.show()
plt.savefig("GP_Energy_Prediction.png", dpi=300, bbox_inches='tight', transparent=True) 

# Acquisition function: qLogExpectedHypervolumeImprovement
ref_point = train_obj.min(dim=0).values - 0.1
partitioning = FastNondominatedPartitioning(ref_point=ref_point, Y=train_obj)
acq_func = qLogExpectedHypervolumeImprovement(
    model=models,
    ref_point=ref_point.tolist(),
    partitioning=partitioning
)

# Optimize acquisition function
num_new_points = 5
candidate, acq_value = optimize_acqf(
    acq_function=acq_func,
    bounds=bounds,
    q=num_new_points,
    num_restarts=10,    
    raw_samples=128,
)

# Spacing constraint (x2 > x1 + 2, x3 > x2 + 2)
def valid_spacing(X):
    valid = []
    for xi in X.cpu().numpy():
        if xi[1] > xi[0] + 2 and xi[2] > xi[1] + 2:
            valid.append(True)
        else:
            valid.append(False)
    return torch.tensor(valid, dtype=torch.bool, device=device)

valid_mask = valid_spacing(candidate)
candidate_valid = candidate[valid_mask]

df_suggestions = pd.DataFrame(candidate_valid.cpu().numpy(), columns=["x1", "x2", "x3", "y1", "y2", "y3"]).round(2)
df_suggestions.to_csv("Gen_N_MOBO_designs.csv", index=False)
print(f"Saved {candidate_valid.shape[0]} valid new designs to Gen_N_MOBO_designs.csv")

# Current Pareto front
pareto_mask = is_non_dominated(train_obj)
pareto_front = train_obj[pareto_mask]

plt.figure(figsize=(7, 5), dpi=300)
plt.scatter(train_obj[:, 0].cpu(), -train_obj[:, 1].cpu(), alpha=0.6, label="All Designs")
plt.scatter(pareto_front[:, 0].cpu(), -pareto_front[:, 1].cpu(), color='red', label="Pareto Front")
plt.xlabel("$I/I_0$ (maximize)")
plt.ylabel("$E/E_0$ (minimize)")
plt.legend()
plt.title("Current Pareto Front")
plt.grid(True)
# plt.tight_layout()
plt.show()

print(acq_value.squeeze().item())