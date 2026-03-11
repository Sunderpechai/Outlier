import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# -----------------------------
# 1. Generate Large Dataset
# -----------------------------
np.random.seed(42)
n_samples = 5000

# Normal cloud behavior
response_time = np.random.normal(200, 30, n_samples)
cpu = np.random.normal(50, 10, n_samples)
memory = np.random.normal(60, 10, n_samples)
network = np.random.normal(100, 20, n_samples)

# Inject anomalies (2%)
n_outliers = int(0.02 * n_samples)
indices = np.random.choice(n_samples, n_outliers, replace=False)

response_time[indices] *= 3
cpu[indices] += 40
memory[indices] += 35
network[indices] *= 2.5

df = pd.DataFrame({
    "response_time_ms": response_time,
    "cpu_usage": cpu,
    "memory_usage": memory,
    "network_io_mb": network
})

df.to_excel("cloud_metrics_lstm.xlsx", index=False)
print("Dataset saved: cloud_metrics_lstm.xlsx")

# -----------------------------
# 2. Normalize Data
# -----------------------------
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df)

# -----------------------------
# 3. Create Sequences
# -----------------------------
def create_sequences(data, window=20):
    X = []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
    return np.array(X)

WINDOW = 20
X = create_sequences(scaled, WINDOW)

# Train only on first 80% (assume mostly normal)
train_size = int(0.8 * len(X))
X_train = X[:train_size]

# -----------------------------
# 4. Build LSTM Autoencoder
# -----------------------------
model = Sequential([
    LSTM(64, activation='relu', input_shape=(WINDOW, X.shape[2]), return_sequences=True),
    LSTM(32, activation='relu', return_sequences=False),
    Dense(X.shape[2])
])

model.compile(optimizer='adam', loss='mse')

model.fit(
    X_train, 
    X_train[:, -1, :],
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    callbacks=[EarlyStopping(patience=3)],
    verbose=1
)

# -----------------------------
# 5. Reconstruction Error
# -----------------------------
pred = model.predict(X)
reconstructed = pred

true = scaled[WINDOW:]
mse = np.mean(np.square(true - reconstructed), axis=1)

threshold = np.percentile(mse, 98)  # top 2%
outliers = mse > threshold

df_result = df.iloc[WINDOW:].copy()
df_result["reconstruction_error"] = mse
df_result["is_outlier"] = outliers

print("\nTotal anomalies detected:", outliers.sum())
print("\nSample anomalies:")
print(df_result[df_result["is_outlier"]].head())

# Save results
df_result.to_excel("cloud_lstm_outliers.xlsx", index=False)
print("\nOutlier file saved: cloud_lstm_outliers.xlsx")

# -----------------------------
# 6. Visualization
# -----------------------------
plt.figure(figsize=(12,6))
plt.plot(mse, label="Reconstruction Error")
plt.axhline(threshold, color='red', linestyle='--', label="Threshold")

plt.scatter(
    np.where(outliers)[0],
    mse[outliers],
    color='orange',
    label="Outliers"
)

plt.title("LSTM Cloud Server Anomaly Detection")
plt.xlabel("Time Index")
plt.ylabel("Reconstruction Error")
plt.legend()
plt.show()
