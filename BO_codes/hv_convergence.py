import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning

"""
from matplotlib import font_manager as fm
import glob
for font_file in glob.glob(r'C:\Windows\Fonts\lmroman*.otf'):
  fm.fontManager.addfont(font_file)
plt.rcParams.update({
  'font.size': 18,
  "text.usetex": False,
  "font.family": "LMRoman10",
  'axes.labelsize': 18,
  'axes.titlesize': 18,
  'xtick.labelsize': 15,
  'ytick.labelsize': 15,
  'legend.fontsize': 18,
  'lines.linewidth': 1.5,
  'grid.linewidth': 0.4,
  'grid.linestyle': '--',
  'grid.alpha': 0.5,
  "mathtext.fontset": "custom",
  "mathtext.rm": "LMRoman10",
  "mathtext.it": "LMRoman10:italic",
  "mathtext.bf": "LMRoman10:bold",
  "svg.fonttype": "none",  # keeps text editable in Inkscape
})
"""


bands = [
    (1, 20, "LHS"),
    (21, 25, "Gen 2"),
    (26, 30, "Gen 3"),
    (31, 35, "Gen 4"),
    (36, 40, "Gen 5"),
    (41, 45, "Gen 6"),
    (46, 50, "Gen 7"),
    (51, 55, "Gen 8"),
    (56, 60, "Gen 9"),
    (61, 65, "Gen 10"),
    (66, 70, "Gen 11"),
    (71, 75, "Gen 12"),
    (76, 80, "Gen 13"),
    (81, 85, "Gen 14"),
    (86, 90, "Gen 15"),
    (91, 95, "Gen 16"),
    (96, 100, "Gen 17")
]


def compute_normalized_hv(csv_file):
    df = pd.read_csv(csv_file)

    df["case_num"] = df["case"].str.extract(r"(\d+)").astype(int)

    impulse = torch.tensor(df["impulse"].values, dtype=torch.double).unsqueeze(-1)
    energy = torch.tensor(df["energy"].values, dtype=torch.double).unsqueeze(-1)

    train_obj = torch.cat([impulse, -energy], dim=-1)

    ref_point = train_obj.min(dim=0).values - 0.1

    hv_list = []
    labels = []

    max_case = df["case_num"].max()

    for start, end, label in bands:
        if start > max_case:
            continue

        actual_end = min(end, max_case)
        mask = df["case_num"] <= actual_end

        obj_subset = train_obj[mask]

        partitioning = FastNondominatedPartitioning(
            ref_point=ref_point,
            Y=obj_subset
        )

        hv = partitioning.compute_hypervolume().item()

        hv_list.append(hv)
        labels.append(label)

    hv_array = np.array(hv_list)
    hv_norm = hv_array / hv_array[0]
    hv_improvement = np.diff(hv_norm) / hv_norm[:-1] * 100

    return labels, hv_array, hv_norm, hv_improvement, ref_point
# -------------------------
# Compute rigid and flexible
# -------------------------
labels_rigid, hv_rigid, hv_norm_rigid, imp_rigid, ref_rigid = compute_normalized_hv(
    "flexible_designs.csv"
)

labels_flex, hv_flex, hv_norm_flex, imp_flex, ref_flex = compute_normalized_hv(
    "rigid_designs.csv"
)


print("Rigid reference point:")
print(f"  impulse dim : {ref_rigid[0].item():.4f}")
print(f"  -energy dim : {ref_rigid[1].item():.4f}")
print()

print("Flexible reference point:")
print(f"  impulse dim : {ref_flex[0].item():.4f}")
print(f"  -energy dim : {ref_flex[1].item():.4f}")
print()

def clean_labels(labels):
    return [l.replace("Gen ", "") for l in labels]
# -------------------------
# Plot normalized HV
# -------------------------
plt.figure()

plt.plot(
    labels_rigid,
    hv_norm_rigid,
    marker="o",
    markersize=8,
    linewidth=2,
    label="Rigid",
    color="red"
)

plt.plot(
    labels_flex,
    hv_norm_flex,
    marker="^",
    markersize=8,
    linewidth=2,
    label="Flexible",
    color="blue"
)

# plt.axhline(
#     y=1,
#     linestyle="--",
#     color="gray",
#     label="LHS baseline"
# )

plt.xlabel("Generation")
# plt.ylabel("Normalized Hypervolume")
plt.ylabel(r"${\mathrm{HV}}/{\mathrm{HV}_{\mathrm{LHS}}}$")
# plt.title("Normalized Hypervolume Convergence")
plt.legend()
# plt.grid(True)
plt.xticks(
    ticks=range(len(labels_rigid)),
    labels=clean_labels(labels_rigid),
    rotation=0
)
plt.tight_layout()

# plt.savefig(
#     "Normalized_Hypervolume_Convergence_Rigid_vs_Flexible.png",
#     dpi=300,
#     transparent=True,
#     bbox_inches="tight"
# )

plt.show()


# # -------------------------
# # Print results
# # -------------------------
# print("\nRigid hypervolume values:")
# for l, hv in zip(labels_rigid, hv_rigid):
#     print(f"{l}: {hv:.4f}")

# print("\nFlexible hypervolume values:")
# for l, hv in zip(labels_flex, hv_flex):
#     print(f"{l}: {hv:.4f}")

# print("\nRigid normalized HV:")
# for l, hv in zip(labels_rigid, hv_norm_rigid):
#     print(f"{l}: {hv:.4f}")

# print("\nFlexible normalized HV:")
# for l, hv in zip(labels_flex, hv_norm_flex):
#     print(f"{l}: {hv:.4f}")

# print("\nRigid normalized HV improvement (%):")
# for l, imp in zip(labels_rigid[1:], imp_rigid):
#     print(f"{l}: {imp:.2f}%")

# print("\nFlexible normalized HV improvement (%):")
# for l, imp in zip(labels_flex[1:], imp_flex):
#     print(f"{l}: {imp:.2f}%")