# ============================================================
# SMART TRAFFIC FLOW PREDICTION SYSTEM
# KALMAN FILTER + DYNAMIC BAYESIAN NETWORK
# GOOGLE COLAB - COMPLETE CODE
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
import os

from google.colab import files
from sklearn.metrics import accuracy_score, classification_report

# ------------------------------------------------------------
# STEP 1: UPLOAD KAGGLE CSV FILE
# ------------------------------------------------------------

print("Upload your Kaggle Traffic Prediction CSV file")

uploaded = files.upload()

file_name = list(uploaded.keys())[0]

# Extract traffic.csv from the uploaded zip archive
with zipfile.ZipFile(file_name, 'r') as z:
    # Find the CSV file inside the uploaded ZIP file
    csv_files = [f for f in z.namelist() if f.endswith('.csv')]
    if not csv_files:
        raise ValueError("No CSV file found inside the uploaded ZIP file.")
    target_csv = csv_files[0]
    with z.open(target_csv) as f:
        df = pd.read_csv(f)

print("\nDataset loaded successfully!")
print(df.head())
print("\nDataset columns:")
print(df.columns.tolist())

# ------------------------------------------------------------
# STEP 2: PREPROCESS DATA
# ------------------------------------------------------------

df.columns = df.columns.str.strip()

# Convert DateTime
df["DateTime"] = pd.to_datetime(
    df["DateTime"], errors="coerce"
)

df["Vehicles"] = pd.to_numeric(
    df["Vehicles"], errors="coerce"
)

df = df.dropna(subset=["DateTime", "Vehicles"])

# Select one junction
if "Junction" in df.columns:
    junction_number = df["Junction"].iloc[0]
    df = df[df["Junction"] == junction_number].copy()
else:
    junction_number = "Unknown"

df = df.sort_values("DateTime").reset_index(drop=True)

traffic = df["Vehicles"].values.astype(float)

print("\nSelected Junction:", junction_number)
print("Total observations:", len(traffic))

if len(traffic) < 30:
    raise ValueError("Dataset is too small for this demonstration.")

# ------------------------------------------------------------
# STEP 3: KALMAN FILTER
# REMOVE NOISE FROM TRAFFIC READINGS
# ------------------------------------------------------------

def kalman_filter(data):

    estimate = float(data[0])
    error = 1.0

    process_noise = 0.05
    measurement_noise = 5.0

    output = []

    for measurement in data:

        # Prediction
        predicted_estimate = estimate
        predicted_error = error + process_noise

        # Kalman gain
        gain = predicted_error / (
            predicted_error + measurement_noise
        )

        # Correction
        estimate = predicted_estimate + gain * (
            measurement - predicted_estimate
        )

        error = (1 - gain) * predicted_error

        output.append(estimate)

    return np.array(output)


filtered_traffic = kalman_filter(traffic)

print("\nKalman filtering completed!")

# ------------------------------------------------------------
# STEP 4: TRAIN AND TEST SPLIT
# ------------------------------------------------------------

split = int(len(filtered_traffic) * 0.80)

train = filtered_traffic[:split]
test = filtered_traffic[split:]

# Learn traffic level boundaries from training data only
low_limit = np.percentile(train, 33)
high_limit = np.percentile(train, 66)

# ------------------------------------------------------------
# STEP 5: DEFINE TRAFFIC STATES
# ------------------------------------------------------------

# 0 = Low
# 1 = Medium
# 2 = High

def classify_traffic(value):

    if value <= low_limit:
        return 0
    elif value <= high_limit:
        return 1
    else:
        return 2


state_names = {
    0: "Low Traffic",
    1: "Medium Traffic",
    2: "High Traffic"
}

train_states = np.array([
    classify_traffic(x) for x in train
])

observed_states = np.array([
    classify_traffic(x) for x in traffic[:split]
])

# ------------------------------------------------------------
# STEP 6: TRAIN DBN-STYLE TEMPORAL MODEL
# ------------------------------------------------------------

# Hidden traffic states:
# Low = 0, Medium = 1, High = 2

N_STATES = 3

# Add Laplace smoothing
transition_matrix = np.ones((N_STATES, N_STATES))
emission_matrix = np.ones((N_STATES, N_STATES))

# Transition probabilities
for i in range(len(train_states) - 1):

    current_state = train_states[i]
    next_state = train_states[i + 1]

    transition_matrix[current_state, next_state] += 1

transition_matrix = (
    transition_matrix /
    transition_matrix.sum(axis=1, keepdims=True)
)

# Observation probabilities
for hidden, observed in zip(train_states, observed_states):

    emission_matrix[hidden, observed] += 1

emission_matrix = (
    emission_matrix /
    emission_matrix.sum(axis=1, keepdims=True)
)

print("\nTransition Probability Matrix:")
print(transition_matrix)

print("\nObservation Probability Matrix:")
print(emission_matrix)

# Average traffic count in each hidden state
state_values = np.array([
    np.mean(train[train_states == s])
    if np.any(train_states == s)
    else np.mean(train)
    for s in range(N_STATES)
])

print("\nAverage vehicle count by state:")
print("Low:", state_values[0])
print("Medium:", state_values[1])
print("High:", state_values[2])

# ------------------------------------------------------------
# STEP 7: DBN NEXT-STEP PREDICTION
# ------------------------------------------------------------

def predict_next(observation, posterior):

    observed_state = classify_traffic(observation)

    # Bayesian update
    posterior = posterior * emission_matrix[:, observed_state]

    posterior = posterior / (posterior.sum() + 1e-12)

    # Predict next hidden state
    next_state_prob = posterior @ transition_matrix

    # Predict expected traffic count
    predicted_count = np.dot(
        next_state_prob, state_values
    )

    return predicted_count, next_state_prob


# Initial state probability
posterior = np.bincount(
    train_states,
    minlength=N_STATES
).astype(float)

posterior = posterior / posterior.sum()

# ------------------------------------------------------------
# STEP 8: PREDICT TEST DATA
# ------------------------------------------------------------

test_raw = traffic[split:]

predictions = []
actual_values = []

# For sequential evaluation, use actual observations
# available at each time point to predict the next point.

for i in range(len(test_raw) - 1):

    predicted, posterior = predict_next(
        test_raw[i], posterior
    )

    predictions.append(predicted)

    actual_values.append(
        filtered_traffic[split + i + 1]
    )

predictions = np.array(predictions)
actual_values = np.array(actual_values)

print("\nPrediction completed!")

# ------------------------------------------------------------
# STEP 9: EVALUATION
# ------------------------------------------------------------

mae = np.mean(
    np.abs(actual_values - predictions)
)

rmse = np.sqrt(
    np.mean((actual_values - predictions) ** 2)
)

print("\n========== MODEL PERFORMANCE ==========")

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))

# ------------------------------------------------------------
# STEP 10: TRAFFIC LEVEL PREDICTION
# ------------------------------------------------------------

predicted_states = [
    classify_traffic(x) for x in predictions
]

actual_states = [
    classify_traffic(x) for x in actual_values
]

print("\n========== TRAFFIC CLASSIFICATION ==========")

print(
    "Classification Accuracy:",
    round(
        accuracy_score(actual_states, predicted_states) * 100,
        2
    ),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        actual_states,
        predicted_states,
        labels=[0, 1, 2],
        target_names=[
            "Low Traffic",
            "Medium Traffic",
            "High Traffic"
        ],
        zero_division=0
    )
)

# ------------------------------------------------------------
# STEP 11: ADAPTIVE TRAFFIC SIGNAL SIMULATION
# ------------------------------------------------------------

def green_signal(state):

    if state == 2:
        return 60
    elif state == 1:
        return 40
    else:
        return 20


latest_prediction = predictions[-1]

latest_state = classify_traffic(latest_prediction)

green_time = green_signal(latest_state)

print("\n========== TRAFFIC SIGNAL ==========")

print(
    "Predicted vehicle count:",
    round(latest_prediction, 2)
)

print(
    "Predicted condition:",
    state_names[latest_state]
)

print(
    "Recommended green signal:",
    green_time,
    "seconds"
)

# ------------------------------------------------------------
# STEP 12: GRAPH - ORIGINAL AND FILTERED DATA
# ------------------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    traffic[:300],
    label="Original Traffic"
)

plt.plot(
    filtered_traffic[:300],
    label="Kalman Filtered Traffic"
)

plt.title("Kalman Filter - Traffic Noise Reduction")
plt.xlabel("Time")
plt.ylabel("Number of Vehicles")
plt.legend()
plt.grid()
plt.show()

# ------------------------------------------------------------
# STEP 13: GRAPH - TRAFFIC PREDICTION
# ------------------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    actual_values[:200],
    label="Actual Traffic"
)

plt.plot(
    predictions[:200],
    label="Predicted Traffic"
)

plt.title("DBN Traffic Flow Prediction")
plt.xlabel("Time Steps")
plt.ylabel("Number of Vehicles")
plt.legend()
plt.grid()
plt.show()

# ------------------------------------------------------------
# STEP 14: GRAPH - TRAFFIC LEVEL
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

traffic_counts = [
    predicted_states.count(0),
    predicted_states.count(1),
    predicted_states.count(2)
]

plt.bar(
    ["Low", "Medium", "High"],
    traffic_counts
)

plt.title("Predicted Traffic Conditions")
plt.xlabel("Traffic Condition")
plt.ylabel("Number of Predictions")
plt.show()

# ------------------------------------------------------------
# STEP 15: SAVE RESULTS
# ------------------------------------------------------------

results = pd.DataFrame({
    "Actual_Traffic": actual_values,
    "Predicted_Traffic": predictions,
    "Predicted_State": [
        state_names[x] for x in predicted_states
    ]
})

results.to_csv(
    "smart_traffic_prediction_results.csv",
    index=False
)

print("\nResults saved successfully!")

files.download(
    "smart_traffic_prediction_results.csv"
)

print("\nPROJECT COMPLETED SUCCESSFULLY!")
