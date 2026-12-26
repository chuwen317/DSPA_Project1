import numpy as np
import matplotlib.pyplot as plt

# 1. Load data
python_output = np.loadtxt("filtered_data.txt")
cpp_output = np.loadtxt("cpp_filtered_data.txt")
clean = np.loadtxt("clean_data.txt")
noisy = np.loadtxt("signal_data.txt")

# 2. Configuration
fs = 50e6
num_taps = 21
delay = (num_taps - 1) // 2

# 3. Align signals
ref_start = 20
ref_end = len(clean) - 20

clean_aligned = clean[ref_start:ref_end]
noisy_aligned = noisy[ref_start:ref_end]

python_aligned = python_output[
    ref_start + delay:ref_end + delay
]

cpp_aligned = cpp_output[
    ref_start + delay:ref_end + delay
]

t = np.arange(len(clean_aligned)) / fs * 1e6

# 4. Calculate output error
error = cpp_output - python_output

# 5. Python and C++ output comparison
plt.figure(figsize=(12, 6))

plt.plot(
    t,
    python_aligned,
    linewidth=2,
    label="Python Output"
)

plt.plot(
    t,
    cpp_aligned,
    linestyle="--",
    label="C++ Output"
)

plt.title("Python vs C++ FIR Filter Output")
plt.xlabel("Time (microseconds)")
plt.ylabel("Amplitude")
plt.xlim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

# 6. Numerical error plot
plt.figure(figsize=(12, 5))

plt.plot(
    np.arange(len(error)),
    error,
    color="red",
    linewidth=0.8
)

plt.title("Numerical Error Between Python and C++")
plt.xlabel("Sample Index")
plt.ylabel("Absolute-Scale Error")
plt.ticklabel_format(
    axis="y",
    style="sci",
    scilimits=(0, 0)
)

plt.grid(True)
plt.tight_layout()

# 7. Complete signal comparison
plt.figure(figsize=(12, 6))

plt.plot(
    t,
    noisy_aligned,
    alpha=0.5,
    label="Noisy Signal"
)

plt.plot(
    t,
    clean_aligned,
    label="Clean Signal"
)

plt.plot(
    t,
    cpp_aligned,
    linestyle="--",
    label="C++ Filtered Signal"
)

plt.title("Clean vs Noisy vs C++ Filtered Signal")
plt.xlabel("Time (microseconds)")
plt.ylabel("Amplitude")
plt.xlim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()