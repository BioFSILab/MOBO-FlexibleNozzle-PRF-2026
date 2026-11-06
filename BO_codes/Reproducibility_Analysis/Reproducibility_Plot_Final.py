import numpy as np
import matplotlib.pyplot as plt
import glob

files = {
    "ZDT1": "ZDT1_Reproducibility_ZDT1/ZDT1_reproducibility_results.npz",
    "ZDT2": "ZDT2_Reproducibility_ZDT2/ZDT2_reproducibility_results.npz",
    "DTLZ2": "DTLZ2_Reproducibility/DTLZ2_reproducibility_results.npz",
}

fig, ax = plt.subplots(figsize=(9, 6))

for name, path in files.items():
    with np.load(path) as results:
        if name == "DTLZ2":
            evaluations = results["evaluation_counts"]
            histories = results["hv_history"]
            mean = np.mean(histories, axis=0)
            std = np.std(histories, axis=0, ddof=1)
        else:
            evaluations = results["evaluations"]
            mean = results["mean_history"]
            std = results["std_history"]

    ax.plot(evaluations, mean, label=name)
    ax.fill_between(evaluations, mean - std, mean + std, alpha=0.18)

ax.set_xlabel("Number of evaluations")
ax.set_ylabel(r"$\log_{10}(\mathrm{HV}_{true}-\mathrm{HV})$")
# ax.set_title("Hypervolume convergence")
# ax.grid(True)
ax.legend()

fig.tight_layout()
# fig.savefig(
#     "Hypervolume_Convergence.svg",
#     format="svg",
#     bbox_inches="tight",
# )
plt.show()