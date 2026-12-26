import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter

# Load existing signals
clean = np.loadtxt("clean_data.txt")
noisy = np.loadtxt("signal_data.txt")

# Fixed filter parameters
fs = 50e6
f_low = 9.5e6
f_high = 10.5e6
noise_std = 0.2

windows = ["boxcar", "hann", "hamming", "blackman"]
tap_values = range(5, 42, 2)

# Common evaluation interval
max_delay = (max(tap_values) - 1) // 2
ref_start = max_delay
ref_end = len(clean) - max_delay

reference = clean[ref_start:ref_end]

plt.figure(figsize=(10, 6))

for window in windows:

    snr_values = []
    minimum_taps = None
    recommended_taps = None

    for num_taps in tap_values:

        coeffs = firwin(
            numtaps=num_taps,
            cutoff=[f_low, f_high],
            pass_zero=False,
            window=window,
            fs=fs
        )

        filtered = lfilter(coeffs, 1.0, noisy)

        delay = (num_taps - 1) // 2

        aligned = filtered[
            ref_start + delay:ref_end + delay
        ]

        p_signal = np.mean(reference**2)
        p_error = np.mean((aligned - reference)**2)

        snr = 10 * np.log10(p_signal / p_error)

        snr_theory = 10 * np.log10(
            0.5 / (noise_std**2 * np.sum(coeffs**2))
        )

        snr_values.append(snr)

        # Minimum passing design
        if snr > 20 and snr_theory > 20:
            if minimum_taps is None:
                minimum_taps = num_taps

        # Design with at least 1 dB theoretical margin
        if snr > 20 and snr_theory >= 21:
            if recommended_taps is None:
                recommended_taps = num_taps

    print(
        f"{window:10s} | "
        f"Minimum taps: {minimum_taps} | "
        f"With margin: {recommended_taps}"
    )

    plt.plot(
        list(tap_values),
        snr_values,
        marker="o",
        label=window
    )

plt.axhline(
    20,
    color="red",
    linestyle="--",
    label="SNR Requirement"
)

plt.xlabel("Number of FIR Taps")
plt.ylabel("Output SNR (dB)")
plt.title("Effect of Window Function on Output SNR")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()