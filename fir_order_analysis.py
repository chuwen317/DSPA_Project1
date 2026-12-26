import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter

# 1. Load the same input data
clean = np.loadtxt("clean_data.txt")
noisy = np.loadtxt("signal_data.txt")

# 2. Fixed filter specifications
fs = 50e6
f_low = 9.5e6
f_high = 10.5e6
noise_std = 0.2

# 3. Range of filter taps
tap_values = range(5, 42, 2)

measured_snr = []
theoretical_snr = []

# Common reference interval for fair comparison
max_delay = (max(tap_values) - 1) // 2
ref_start = max_delay
ref_end = len(clean) - max_delay

reference = clean[ref_start:ref_end]

print("Taps\tOrder\tMeasured SNR\tTheoretical SNR\tStatus")

# 4. Evaluate different filter lengths
for num_taps in tap_values:

    coeffs = firwin(
        numtaps=num_taps,
        cutoff=[f_low, f_high],
        pass_zero=False,
        window="hamming",
        fs=fs
    )

    # Apply FIR filter
    filtered = lfilter(coeffs, 1.0, noisy)

    # Align output with the common reference
    delay = (num_taps - 1) // 2

    filtered_aligned = filtered[
        ref_start + delay:ref_end + delay
    ]

    # Calculate measured SNR
    error = filtered_aligned - reference

    p_signal = np.mean(reference ** 2)
    p_noise = np.mean(error ** 2)

    snr = 10 * np.log10(p_signal / p_noise)

    # Calculate theoretical output SNR
    p_noise_theory = noise_std**2 * np.sum(coeffs**2)

    snr_theory = 10 * np.log10(
        0.5 / p_noise_theory
    )

    measured_snr.append(snr)
    theoretical_snr.append(snr_theory)

    status = "PASS" if snr > 20 else "FAIL"

    print(
        f"{num_taps}\t"
        f"{num_taps-1}\t"
        f"{snr:.2f} dB\t"
        f"{snr_theory:.2f} dB\t"
        f"{status}"
    )

# 5. Plot SNR against number of taps
plt.figure(figsize=(10, 6))

plt.plot(
    list(tap_values),
    measured_snr,
    marker="o",
    label="Measured SNR"
)

plt.plot(
    list(tap_values),
    theoretical_snr,
    linestyle="--",
    label="Theoretical SNR"
)

plt.axhline(
    20,
    color="red",
    linestyle="--",
    label="Minimum SNR Requirement"
)

plt.xlabel("Number of FIR Taps")
plt.ylabel("Output SNR (dB)")
plt.title("Effect of FIR Filter Length on Output SNR")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()