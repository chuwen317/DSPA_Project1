import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter

# 1. Load existing signals
clean = np.loadtxt("clean_data.txt")
noisy = np.loadtxt("signal_data.txt")

# 2. Fixed parameters
fs = 50e6
fc = 10e6
noise_std = 0.2
window = "boxcar"

# 3. Bandwidth and filter length candidates
bandwidth_values = [
    0.2e6, 0.5e6, 1e6, 1.5e6,
    2e6, 3e6, 4e6, 5e6
]

tap_values = range(5, 42, 2)

# Common reference interval
max_delay = (max(tap_values) - 1) // 2
ref_start = max_delay
ref_end = len(clean) - max_delay

reference = clean[ref_start:ref_end]

plt.figure(figsize=(12, 7))

print("Bandwidth | Minimum taps | Taps with margin")
print("-" * 50)

# 4. Evaluate different bandwidths
for bandwidth in bandwidth_values:

    f_low = fc - bandwidth / 2
    f_high = fc + bandwidth / 2

    snr_values = []

    minimum_taps = None
    recommended_taps = None

    for num_taps in tap_values:

        # Generate coefficients
        coeffs = firwin(
            numtaps=num_taps,
            cutoff=[f_low, f_high],
            pass_zero=False,
            window=window,
            fs=fs
        )

        # Filter the noisy signal
        filtered = lfilter(coeffs, 1.0, noisy)

        # Align filtered output
        delay = (num_taps - 1) // 2

        aligned = filtered[
            ref_start + delay:ref_end + delay
        ]

        # Calculate measured SNR
        p_signal = np.mean(reference**2)
        p_error = np.mean((aligned-reference)**2)

        snr = 10 * np.log10(p_signal / p_error)

        # Calculate theoretical SNR
        p_noise_theory = (
            noise_std**2 * np.sum(coeffs**2)
        )

        snr_theory = 10 * np.log10(
            0.5 / p_noise_theory
        )

        snr_values.append(snr)

        # Minimum passing design
        if snr > 20 and snr_theory > 20:
            if minimum_taps is None:
                minimum_taps = num_taps

        # Design with theoretical SNR margin
        if snr > 20 and snr_theory >= 21:
            if recommended_taps is None:
                recommended_taps = num_taps

    print(
        f"{bandwidth/1e6:5.2f} MHz | "
        f"{str(minimum_taps):12s} | "
        f"{recommended_taps}"
    )

    # Plot results
    plt.plot(
        list(tap_values),
        snr_values,
        marker="o",
        label=f"BW = {bandwidth/1e6:g} MHz"
    )

# 5. Plot SNR requirement
plt.axhline(
    20,
    color="red",
    linestyle="--",
    label="SNR Requirement"
)

plt.xlabel("Number of FIR Taps")
plt.ylabel("Output SNR (dB)")
plt.title("Effect of Filter Bandwidth on Output SNR")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
