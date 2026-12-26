import numpy as np
from scipy.signal import lfilter
from time import perf_counter
from statistics import median

# 1. Load data
coeffs = np.loadtxt("coeffs.txt")
noisy = np.loadtxt("signal_data.txt")

num_taps = len(coeffs)

repetitions = 1000
trials = 5

total_samples = len(noisy) * repetitions

# 2. Report benchmark results
def report(name, times):

    elapsed = median(times)

    throughput = total_samples / elapsed / 1e6
    time_per_sample = elapsed / total_samples * 1e9

    print(f"\n{name}")
    print("-" * 40)
    print(f"Processed samples: {total_samples}")
    print(f"Median execution time: {elapsed:.6f} s")
    print(f"Throughput: {throughput:.6f} MSPS")
    print(f"Time per sample: {time_per_sample:.2f} ns")

# 3. Benchmark SciPy lfilter
scipy_times = []

# Preserve filter state between blocks
zi = np.zeros(num_taps - 1)

# Warm-up
output, zi = lfilter(
    coeffs, 1.0, noisy, zi=zi
)

for trial in range(trials):

    start = perf_counter()

    for repeat in range(repetitions):

        output, zi = lfilter(
            coeffs, 1.0, noisy, zi=zi
        )

    end = perf_counter()

    scipy_times.append(end - start)

report("Python SciPy FIR", scipy_times)

# 4. Explicit Python direct-form FIR
coeff_list = coeffs.tolist()
noisy_list = noisy.tolist()

delay_line = [0.0] * num_taps
output_list = [0.0] * len(noisy_list)

def fir(input_sample):

    # Shift delay line
    for i in range(num_taps - 1, 0, -1):

        delay_line[i] = delay_line[i - 1]

    # Store latest sample
    delay_line[0] = input_sample

    # Multiply and accumulate
    acc = 0.0

    for i in range(num_taps):

        acc += coeff_list[i] * delay_line[i]

    return acc

# Warm-up
for sample in noisy_list:
    fir(sample)

# 5. Benchmark direct-form Python
direct_times = []

for trial in range(trials):

    start = perf_counter()

    for repeat in range(repetitions):

        for i, sample in enumerate(noisy_list):

            output_list[i] = fir(sample)

    end = perf_counter()

    direct_times.append(end - start)

report("Python Direct-Form FIR", direct_times)