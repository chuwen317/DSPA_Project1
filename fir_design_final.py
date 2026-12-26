import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter, freqz

# 1. Load original assignment data
clean_signal = np.loadtxt("clean_data.txt")
noisy_signal = np.loadtxt("signal_data.txt")

# 2. Final filter specifications
fs = 50e6
fc = 10e6
f_low = 9.5e6
f_high = 10.5e6
num_taps = 21
window = "boxcar"

# 3. Generate finalized FIR coefficients
coeffs = firwin(
    numtaps=num_taps,
    cutoff=[f_low, f_high],
    pass_zero=False,
    window=window,
    fs=fs
)

# 4. Export coefficients
np.savetxt("coeffs.txt", coeffs, fmt="%.12f")

# Reload exported coefficients so Python and C++
# use exactly the same coefficient values
coeffs = np.loadtxt("coeffs.txt")

# 5. Apply causal FIR filter
filtered_signal = lfilter(
    coeffs, 1.0, noisy_signal
)

# 6. Export complete filtered output
np.savetxt(
    "filtered_data.txt",
    filtered_signal,
    fmt="%.12f"
)

# 7. Calculate group delay
delay = (num_taps - 1) // 2

# Maintain the common evaluation interval
# used during previous optimization experiments
ref_start = 20
ref_end = len(clean_signal) - 20

clean_aligned = clean_signal[
    ref_start:ref_end
]

noisy_aligned = noisy_signal[
    ref_start:ref_end
]

filtered_aligned = filtered_signal[
    ref_start + delay:ref_end + delay
]

# 8. Calculate SNR
def calculate_snr(signal, reference):

    p_signal = np.mean(reference**2)
    p_error = np.mean((signal - reference)**2)

    return 10 * np.log10(p_signal / p_error)

snr_input = calculate_snr(
    noisy_aligned, clean_aligned
)

snr_output = calculate_snr(
    filtered_aligned, clean_aligned
)

# 9. Calculate theoretical SNR
noise_std = 0.2

snr_theory = 10 * np.log10(
    0.5 / (noise_std**2 * np.sum(coeffs**2))
)

# 10. Check coefficient symmetry
symmetric = np.allclose(
    coeffs,
    coeffs[::-1]
)

# 11. Display final results
print("FINAL FIR FILTER DESIGN")
print("-" * 40)

print("Window:", window)
print("Number of taps:", num_taps)
print("Filter order:", num_taps - 1)
print("Filter delay:", delay, "samples")
print(f"Filter delay: {delay/fs*1e9:.2f} ns")

print(f"Input SNR: {snr_input:.2f} dB")
print(f"Output SNR: {snr_output:.2f} dB")

print(
    f"SNR Improvement: "
    f"{snr_output-snr_input:.2f} dB"
)

print(f"Theoretical SNR: {snr_theory:.2f} dB")
print("Symmetric coefficients:", symmetric)

print("Input samples:", len(noisy_signal))
print("Output samples:", len(filtered_signal))
print("SNR evaluation samples:", len(clean_aligned))

print("\nFIR Coefficients:")

for i, coefficient in enumerate(coeffs):
    print(f"h[{i:2d}] = {coefficient:.12f}")

# 12. Plot frequency response
w, h = freqz(
    coeffs,
    worN=8192,
    fs=fs
)

magnitude_db = 20 * np.log10(
    np.maximum(np.abs(h), 1e-12)
)

plt.figure(figsize=(10, 5))

plt.plot(
    w / 1e6,
    magnitude_db,
    label="Magnitude response"
)

plt.axvline(
    fc / 1e6,
    color="red",
    linestyle="--",
    label="10 MHz"
)

plt.axvline(
    f_low / 1e6,
    color="gray",
    linestyle=":",
    label="Cutoff settings"
)

plt.axvline(
    f_high / 1e6,
    color="gray",
    linestyle=":"
)

plt.title("Final 21-Tap FIR Bandpass Filter")
plt.xlabel("Frequency (MHz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# 13. Plot filter coefficients
plt.figure(figsize=(10, 5))

plt.stem(
    np.arange(num_taps),
    coeffs
)

plt.title("Final FIR Filter Impulse Response")
plt.xlabel("Sample index")
plt.ylabel("Coefficient amplitude")
plt.grid(True)
plt.tight_layout()

# 14. Plot signal comparison
t = np.arange(len(clean_aligned)) / fs * 1e6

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
    filtered_aligned,
    linestyle="--",
    label="Filtered Signal"
)

plt.title("Final FIR Filter Signal Comparison")
plt.xlabel("Time (microseconds)")
plt.ylabel("Amplitude")
plt.xlim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()