import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from botorch.utils.multi_objective.pareto import is_non_dominated

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.double

# Load data
df = pd.read_csv("rigid_designs.csv")

# Extract numeric case number (case_1 → 1)
df["case_num"] = df["case"].str.extract(r"(\d+)").astype(int)

# Convert to tensors
impulse = torch.tensor(df["impulse"].values, dtype=dtype, device=device).unsqueeze(-1)
energy = torch.tensor(df["energy"].values, dtype=dtype, device=device).unsqueeze(-1)

# Convert to maximization form
train_obj = torch.cat([impulse, -energy], dim=-1)

# Compute Pareto front
pareto_mask = is_non_dominated(train_obj)

# Convert for plotting
x_all = train_obj[:, 0].cpu().numpy()
y_all = -train_obj[:, 1].cpu().numpy()

# Pareto points
pareto_indices = pareto_mask.cpu().numpy()
x_pf = x_all[pareto_indices]
y_pf = y_all[pareto_indices]
case_nums_pf = df.loc[pareto_indices, "case_num"].values

# ---- Plot ----
plt.figure()

# All points (dim)
plt.scatter(
    x_all, y_all,
    color="tab:blue",
    alpha=0.5,
    label="All Designs"
)

# Pareto front (highlight)
plt.scatter(
    x_pf, y_pf,
    color="red",
    s=70,
    edgecolor="black",
    label="Pareto Front"
)

# y = x line
y = np.array([0,1,2,3,4,5,6])
x = np.array([0,1,2,3,4,5,6])
plt.plot(x, y, 'black', linestyle='--', label="y = x")

# Labels
plt.xlabel("$I/I_0$")
plt.ylabel("$E/E_0$")
plt.xlim(0, 5)
plt.xticks([0, 1, 2, 3, 4, 5])
plt.ylim(0, 22)
plt.yticks([0, 5, 10, 15, 20])
plt.legend()
plt.show()

# Save figure
# plt.savefig("Pareto_Front_rigid.png", dpi=300, transparent=True, bbox_inches="tight")