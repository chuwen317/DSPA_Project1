import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter

# 1. Load original clean and noisy signals
clean = np.loadtxt("clean_data.txt")
noisy = np.loadtxt("signal_data.txt")

# 2. Filter specifications
fs = 50e6
f_low = 9.5e6
f_high = 10.5e6
noise_std = 0.2

tap_values = [17, 19, 21, 23, 25, 29]
num_trials = 1000

# 3. Generate independent noise sequences
# Fixed seed ensures reproducibility
rng = np.random.default_rng(42)

noise = rng.normal(
    0,
    noise_std,
    size=(num_trials, len(clean))
)

test_signals = clean[np.newaxis, :] + noise

# 4. Common evaluation interval
ref_start = 20
ref_end = len(clean) - 20

reference = clean[ref_start:ref_end]
p_signal = np.mean(reference**2)

all_snr = []

print(
    "Taps | Original SNR | Mean SNR | "
    "5th Percentile | Pass Rate"
)

print("-" * 75)

# 5. Evaluate candidate filters
for num_taps in tap_values:

    coeffs = firwin(
        numtaps=num_taps,
        cutoff=[f_low, f_high],
        pass_zero=False,
        window="boxcar",
        fs=fs
    )

    delay = (num_taps - 1) // 2

    # Verify original assignment input
    original_output = lfilter(coeffs, 1.0, noisy)

    original_aligned = original_output[
        ref_start + delay:ref_end + delay
    ]

    original_snr = 10 * np.log10(
        p_signal /
        np.mean((original_aligned - reference)**2)
    )

    # Filter all independent test signals
    filtered = lfilter(
        coeffs,
        1.0,
        test_signals,
        axis=1
    )

    aligned = filtered[
        :,
        ref_start + delay:ref_end + delay
    ]

    # Calculate SNR for every trial
    error = aligned - reference

    p_noise = np.mean(error**2, axis=1)

    snr_values = 10 * np.log10(
        p_signal / p_noise
    )

    all_snr.append(snr_values)

    mean_snr = np.mean(snr_values)
    percentile_5 = np.percentile(snr_values, 5)

    pass_rate = np.mean(
        snr_values > 20
    ) * 100

    print(
        f"{num_taps:4d} | "
        f"{original_snr:8.2f} dB | "
        f"{mean_snr:8.2f} dB | "
        f"{percentile_5:8.2f} dB | "
        f"{pass_rate:6.2f}%"
    )

# 6. Plot SNR distribution
plt.figure(figsize=(10, 6))

plt.boxplot(
    all_snr,
    tick_labels=tap_values,
    showfliers=False
)

plt.axhline(
    20,
    color="red",
    linestyle="--",
    label="SNR Requirement"
)

plt.xlabel("Number of FIR Taps")
plt.ylabel("Output SNR (dB)")
plt.title("FIR Filter Robustness Across 1000 Noise Realizations")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()