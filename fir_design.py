import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter, freqz

# 1. Load generated signals
clean_signal = np.loadtxt("clean_data.txt")
noisy_signal = np.loadtxt("signal_data.txt")

# 2. Filter specifications
fs = 50e6
f_low = 9.5e6
f_high = 10.5e6
num_taps = 41

# 3. Design FIR bandpass filter
coeffs = firwin(
    numtaps=num_taps,
    cutoff=[f_low, f_high],
    pass_zero=False,
    window="hamming",
    fs=fs
)

# 4. Apply FIR filter
filtered_signal = lfilter(coeffs, 1.0, noisy_signal)

# 5. Account for FIR group delay and startup transient
delay = (num_taps - 1) // 2
start = num_taps - 1

filtered_aligned = filtered_signal[start:]

clean_aligned = clean_signal[
    start-delay:len(clean_signal)-delay
]

noisy_aligned = noisy_signal[
    start-delay:len(noisy_signal)-delay
]

# 6. Calculate SNR
def calculate_snr(signal, reference):
    noise = signal - reference
    p_signal = np.mean(reference ** 2)
    p_noise = np.mean(noise ** 2)

    return 10 * np.log10(p_signal / p_noise)

snr_input = calculate_snr(noisy_aligned, clean_aligned)
snr_output = calculate_snr(filtered_aligned, clean_aligned)

# 7. Display results
print("Number of taps:", num_taps)
print("Filter order:", num_taps - 1)
print("Filter delay:", delay, "samples")

print(f"Input SNR: {snr_input:.2f} dB")
print(f"Output SNR: {snr_output:.2f} dB")
print(f"SNR Improvement: {snr_output-snr_input:.2f} dB")

# 8. Export coefficients and reference output
np.savetxt("coeffs.txt", coeffs, fmt="%.12f")
np.savetxt("filtered_data.txt", filtered_signal, fmt="%.12f")

# 9. Plot frequency response
w, h = freqz(coeffs, worN=8192, fs=fs)

plt.figure(figsize=(10, 5))

plt.plot(
    w / 1e6,
    20 * np.log10(np.maximum(np.abs(h), 1e-12))
)

plt.axvline(
    10,
    color="red",
    linestyle="--",
    label="10 MHz"
)

plt.title("FIR Bandpass Filter Frequency Response")
plt.xlabel("Frequency (MHz)")
plt.ylabel("Magnitude (dB)")
plt.grid(True)
plt.legend()
plt.tight_layout()

# 10. Compare signals
t = np.arange(len(clean_aligned)) / fs * 1e6

plt.figure(figsize=(12, 6))

plt.plot(
    t, noisy_aligned,
    alpha=0.5,
    label="Noisy Signal"
)

plt.plot(
    t, clean_aligned,
    label="Clean Signal"
)

plt.plot(
    t, filtered_aligned,
    linestyle="--",
    label="Filtered Signal"
)

plt.title("Clean vs Noisy vs Filtered Signal")
plt.xlabel("Time (microseconds)")
plt.ylabel("Amplitude")
plt.xlim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()