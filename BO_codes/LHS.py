import numpy as np
import csv
from scipy.stats import qmc

n_samples = 20
delta = 2
x_min = 3
x_max = [13, 26, 40]
y_bounds = [-3, 3]

# LHS sampling
sampler = qmc.LatinHypercube(d=6)
lhs_samples = sampler.random(n=n_samples)

designs = []

for s in lhs_samples:
    x_raw = np.sort(s[:3])
    y_raw = s[3:]

    x1 = x_min + x_raw[0] * (x_max[0] - x_min)
    x2 = max(x1 + delta, x_min + x_raw[1] * (x_max[1] - x_min))
    x3 = max(x2 + delta, x_min + x_raw[2] * (x_max[2] - x_min))

    x_vals = [x1, x2, x3]
    y_vals = y_bounds[0] + y_raw * (y_bounds[1] - y_bounds[0])

    design = [round(val, 2) for val in (x_vals + list(y_vals))]
    designs.append(design)

designs = np.array(designs)

print("First 20 design points:")
for d in designs[:21]:
    print(f"x: {d[:3]}, y: {d[3:]}")

filename = "LHS_sampled_nozzle_designs.csv"

with open(filename, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['x1', 'y1', 'x2', 'y2', 'x3', 'y3'])
    
    for d in designs:
        row = [d[0], d[3], d[1], d[4], d[2], d[5]]
        writer.writerow(row)

print(f"\n{len(designs)} design points written to '{filename}'")