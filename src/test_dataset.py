import wfdb
import matplotlib.pyplot as plt

# Load MIT-BIH recording 100
record = wfdb.rdrecord("100", pn_dir="mitdb")

# Load heartbeat annotations
annotation = wfdb.rdann("100", "atr", pn_dir="mitdb")

# Extract ECG signal
ecg = record.p_signal[:, 0]
fs = record.fs

# Display information
print("ECG-GUARD DATASET INFORMATION")
print("--------------------------------")
print("Sampling Frequency:", fs, "Hz")
print("Signal Shape:", record.p_signal.shape)
print("Available Leads:", record.sig_name)

print("\nFirst 10 annotation positions:")
print(annotation.sample[:10])

print("\nFirst 10 annotation symbols:")
print(annotation.symbol[:10])

# Plot first 10 seconds
plt.figure(figsize=(14, 5))
plt.plot(ecg[:10 * fs])

plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.title("MIT-BIH ECG Recording 100")
plt.grid(True)

plt.tight_layout()
plt.show()