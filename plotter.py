import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
import re

# ---------- Input file ----------
default_file = "src/res.txt"

if len(sys.argv) > 1:
    input_file = sys.argv[1]
else:
    input_file = default_file

input_path = Path(input_file)

# ---------- Output file ----------
plots_dir = Path("plots")
plots_dir.mkdir(exist_ok=True)

stem = input_path.stem  # filename without extension

suffix = ""
if stem.startswith("res"):
    suffix = stem[3:]  # everything after 'res'
else:
    suffix = "_" + stem  # fallback if filename doesn't start with res

output_file = plots_dir / f"figure{suffix}.png"

# ---------- Data containers ----------
x = []
y = []
xgt = []
ygt = []
time = []

# ---------- Read estimated trajectory ----------
with open(input_path, 'r') as file:
    for line in file:
        word = line.split()
        x.append(float(word[0]))
        y.append(float(word[1]))
        time.append(float(word[2]))

# ---------- Read ground truth ----------
with open('pf_slam.txt', 'r') as file:
    for line in file:
        word = line.split()
        xgt.append(float(word[1]))
        ygt.append(float(word[2]))

# ---------- Plot ----------
fig, (ax1, ax2, ax3) = plt.subplots(3)

ax1.scatter(x, y, color='blue', s=5)
ax1.set_title("Estimated trajectory")

ax2.scatter(xgt, ygt, color='green', s=5)
ax2.set_title("Ground truth")

t = [i for i in range(len(time))]
ax3.plot(t, time)
ax3.set_title("Computation time")

plt.tight_layout()

# ---------- Save figure ----------
plt.savefig(output_file, dpi=300)

print(f"Figure saved to: {output_file}")

plt.show()