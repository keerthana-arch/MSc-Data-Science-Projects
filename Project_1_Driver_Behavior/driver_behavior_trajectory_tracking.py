# ============================================================

# PROJECT:

# DRIVER BEHAVIOR AND VEHICLE TRAJECTORY TRACKING

# ALGORITHMS: KALMAN FILTER + HIDDEN MARKOV MODEL (HMM)

# DATASET: NGSIM [US-101 / I-80](https://www.google.com/maps/search/US-101+%2F+I-80?entry=gmail&source=g) Trajectories

# PLATFORM: GOOGLE COLAB

# ============================================================

# In Google Colab, run this once in a separate cell:
# !pip -q install numpy pandas matplotlib scikit-learn hmmlearn

import pandas as pd

import numpy as np

import matplotlib.pyplot as plt

import os

import zipfile

from google.colab import files

from sklearn.preprocessing import StandardScaler

from hmmlearn.hmm import GaussianHMM

print("PROJECT STARTED")

# ============================================================

# STEP 1: LOAD DATASET FROM ARCHIVE WITH CORRECT HEADERS

# ============================================================

archive_path = "/content/archive (14).zip"

target_file = "trajectories-0750am-0805am.txt"

# Correct NGSIM text-file trajectory layout

column_names = [

    "id",          # 1: Vehicle ID

    "frame",       # 2: Frame ID

    "total_frames",# 3: Total Frames

    "epoch_ms",    # 4: Epoch Milliseconds

    "local_x",     # 5: Lateral position (feet)

    "local_y",     # 6: Longitudinal position (feet)

    "global_x",    # 7: Global X

    "global_y",    # 8: Global Y

    "length",      # 9: Vehicle Length

    "width",       # 10: Vehicle Width

    "class",       # 11: Vehicle Class

    "speed",       # 12: Vehicle Speed (ft/s)

    "acceleration",# 13: Vehicle Acceleration (ft/s^2)

    "lane_id",     # 14: Lane ID

    "preceding_id",# 15: Preceding vehicle ID

    "following_id",# 16: Following vehicle ID

    "spacing",     # 17: Space Headway (ft)

    "headway"      # 18: Time Headway (s)

]

# Open the zip archive and read the specific trajectory file

with zipfile.ZipFile(archive_path, 'r') as z:

    with z.open(target_file) as f:

        # Read using whitespace separator, assign correct custom column names, and set header=None

        df = pd.read_csv(f, sep=r'\s+', names=column_names, header=None)

# Convert units from Feet to Meters (1 foot = 0.3048 meters)

FEET_TO_METERS = 0.3048

df["x"] = df["local_x"] * FEET_TO_METERS

df["y"] = df["local_y"] * FEET_TO_METERS

df["xVelocity"] = df["speed"] * FEET_TO_METERS

df["yVelocity"] = 0.0

df["xAcceleration"] = df["acceleration"] * FEET_TO_METERS

df["yAcceleration"] = 0.0

print("\nDataset loaded successfully!")

print("Dataset shape:", df.shape)

print("Columns:", df.columns.tolist())

display(df.head())

# ============================================================

# STEP 2: CHECK REQUIRED COLUMNS

# ============================================================

required_columns = [

    "frame", "id", "x", "y",

    "xVelocity", "yVelocity",

    "xAcceleration", "yAcceleration"

]

missing = [

    col for col in required_columns

    if col not in df.columns

]

if missing:

    raise ValueError(

        "Missing columns: " + str(missing) +

        ". Please check dataset structure."

    )

df = df.dropna(subset=required_columns).copy()

df = df.sort_values(["id", "frame"]).reset_index(drop=True)

# NGSIM recorded data runs at 10 frames per second (0.1s sample time).

FRAME_RATE = 10

DT = 1 / FRAME_RATE

# ============================================================

# STEP 3: KALMAN FILTER

# ============================================================

# State = [x, y, vx, vy]

# Measurement = [x, y]

# ============================================================

def kalman_filter_trajectory(vehicle_data):

    measurements = vehicle_data[

        ["x", "y"]

    ].values.astype(float)

    n = len(measurements)

    if n == 0:

        return vehicle_data

    F = np.array([

        [1, 0, DT, 0],

        [0, 1, 0, DT],

        [0, 0, 1, 0],

        [0, 0, 0, 1]

    ])

    H = np.array([

        [1, 0, 0, 0],

        [0, 1, 0, 0]

    ])

    Q = np.eye(4) * 0.05

    R = np.eye(2) * 0.5

    state = np.array([

        measurements[0, 0],

        measurements[0, 1],

        vehicle_data["xVelocity"].iloc[0],

        vehicle_data["yVelocity"].iloc[0]

    ])

    P = np.eye(4)

    filtered = []

    for z in measurements:

        # Prediction

        state_pred = F @ state

        P_pred = F @ P @ F.T + Q

        # Measurement correction

        innovation = z - H @ state_pred

        S = H @ P_pred @ H.T + R

        K = P_pred @ H.T @ np.linalg.inv(S)

        state = state_pred + K @ innovation

        P = (np.eye(4) - K @ H) @ P_pred

        filtered.append(state.copy())

    filtered = np.array(filtered)

    vehicle_data = vehicle_data.copy()

    vehicle_data["filtered_x"] = filtered[:, 0]

    vehicle_data["filtered_y"] = filtered[:, 1]

    vehicle_data["filtered_vx"] = filtered[:, 2]

    vehicle_data["filtered_vy"] = filtered[:, 3]

    return vehicle_data

# ============================================================

# STEP 4: APPLY KALMAN FILTER TO EACH VEHICLE

# ============================================================

print("\nApplying Kalman Filter...")

processed_groups = []

# Process a subset of unique vehicle IDs for efficiency

unique_ids = df["id"].unique()[:150]

for vehicle_id in unique_ids:

    group = df[df["id"] == vehicle_id].sort_values("frame").copy()

    if len(group) < 15:

        continue

    filtered_group = kalman_filter_trajectory(group)

    processed_groups.append(filtered_group)

if not processed_groups:

    raise ValueError("No vehicle has enough observations.")

data = pd.concat(

    processed_groups,

    ignore_index=True

)

print("Kalman filtering completed!")

print("Processed vehicles:", data["id"].nunique())

display(data.head())

# ============================================================

# STEP 5: EXTRACT DRIVER BEHAVIOR FEATURES

# ============================================================

data["speed_calc"] = np.sqrt(

    data["filtered_vx"] ** 2 +

    data["filtered_vy"] ** 2

)

data["longitudinal_acc"] = data["xAcceleration"]

# Lateral features calculated from coordinate derivatives

data["lateral_speed"] = np.abs(data["filtered_vx"])

data["lateral_acc"] = np.abs(data["xAcceleration"])

features = [

    "speed_calc",

    "longitudinal_acc",

    "lateral_speed",

    "lateral_acc"

]

# Remove invalid feature values

data = data.replace(

    [np.inf, -np.inf], np.nan

).dropna(subset=features)

print("\nDriver behavior features:")

display(data[features].head())

# ============================================================

# STEP 6: PREPARE SEQUENCES FOR HMM

# ============================================================

print("\nPreparing vehicle sequences for HMM...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(data[features])

data[[

    "scaled_speed",

    "scaled_longitudinal_acc",

    "scaled_lateral_speed",

    "scaled_lateral_acc"

]] = X_scaled

hmm_features = [

    "scaled_speed",

    "scaled_longitudinal_acc",

    "scaled_lateral_speed",

    "scaled_lateral_acc"

]

sequences = []

sequence_lengths = []

valid_indexes = []

for vehicle_id, group in data.groupby("id"):

    indexes = group.index.to_list()

    values = group[hmm_features].values

    if len(values) < 15:

        continue

    sequences.append(values)

    sequence_lengths.append(len(values))

    valid_indexes.extend(indexes)

if not sequences:

    raise ValueError("Not enough vehicle sequences for HMM.")

X_hmm = np.vstack(sequences)

print("Total HMM observations:", len(X_hmm))

print("Vehicle sequences:", len(sequence_lengths))

# ============================================================

# STEP 7: TRAIN HIDDEN MARKOV MODEL

# ============================================================

print("\nTraining Hidden Markov Model...")

hmm_model = GaussianHMM(

    n_components=4,

    covariance_type="diag",

    n_iter=100,

    random_state=42,

    min_covar=0.01

)

hmm_model.fit(

    X_hmm,

    lengths=sequence_lengths

)

print("HMM training completed!")

hidden_states = hmm_model.predict(

    X_hmm,

    lengths=sequence_lengths

)

data["hidden_state"] = np.nan

data.loc[valid_indexes, "hidden_state"] = hidden_states

data["hidden_state"] = data["hidden_state"].astype("Int64")

# ============================================================

# STEP 8: INTERPRET HIDDEN STATES

# ============================================================

state_summary = data.groupby("hidden_state")[[

    "longitudinal_acc",

    "lateral_speed",

    "speed_calc"

]].mean()

print("\nHMM state summary:")

display(state_summary)

state_names = {}

for state in state_summary.index:

    row = state_summary.loc[state]

    # Classify driving dynamic modes relative to calculated properties

    if row["lateral_speed"] > state_summary["lateral_speed"].median() * 1.5:

        name = "Turning / Lateral Movement"

    elif row["longitudinal_acc"] > 0.15:

        name = "Acceleration"

    elif row["longitudinal_acc"] < -0.15:

        name = "Braking / Deceleration"

    else:

        name = "Normal / Steady Driving"

    state_names[int(state)] = name

data["driver_behavior"] = data["hidden_state"].map(state_names)

print("\nDetected driver behavior:")

print(data["driver_behavior"].value_counts())

# ============================================================

# STEP 9: VEHICLE TRAJECTORY VISUALIZATION

# ============================================================

vehicle_id = data["id"].iloc[0]

vehicle = data[data["id"] == vehicle_id].sort_values("frame")

plt.figure(figsize=(10, 6))

plt.plot(

    vehicle["x"],

    vehicle["y"],

    label="Original trajectory (meters)",

    alpha=0.6

)

plt.plot(

    vehicle["filtered_x"],

    vehicle["filtered_y"],

    label="Kalman filtered trajectory (meters)"

)

plt.xlabel("X Position (meters)")

plt.ylabel("Y Position (meters)")

plt.title("Vehicle Trajectory Tracking - Vehicle " + str(vehicle_id))

plt.legend()

plt.grid()

plt.show()

# ============================================================

# STEP 10: SPEED MONITORING

# ============================================================

plt.figure(figsize=(12, 5))

plt.plot(

    vehicle["frame"],

    vehicle["speed_calc"]

)

plt.xlabel("Frame")

plt.ylabel("Speed (m/s)")

plt.title("Vehicle Speed Monitoring")

plt.grid()

plt.show()

# ============================================================

# STEP 11: DRIVER BEHAVIOR GRAPH

# ============================================================

behavior_counts = data["driver_behavior"].value_counts()

plt.figure(figsize=(9, 5))

behavior_counts.plot(kind="bar")

plt.xlabel("Driver Behavior")

plt.ylabel("Number of Observations")

plt.title("Detected Driver Behavior Patterns")

plt.xticks(rotation=25)

plt.tight_layout()

plt.show()

# ============================================================

# STEP 12: COLLISION RISK INDICATOR

# ============================================================

if "headway" in data.columns:

    valid_ttc = data[(data["headway"] >= 0) & (data["headway"] < 100)].copy()

    valid_ttc["risk_indicator"] = np.where(

        valid_ttc["headway"] <= 1.5,

        "High Collision risk",

        np.where(

            valid_ttc["headway"] <= 3.0,

            "Medium Collision risk",

            "Lower Collision risk"

        )

    )

    print("\nHeadway risk indicator:")

    print(valid_ttc["risk_indicator"].value_counts())

else:

    print("\nHeadway column not available. Collision risk indicator skipped.")

# ============================================================

# STEP 13: SHOW FINAL RESULTS

# ============================================================

print("\n========== FINAL PROJECT RESULTS ==========")

print("Vehicles processed:", data["id"].nunique())

print("Trajectory observations:", len(data))

print("\nDriver behavior distribution:")

print(data["driver_behavior"].value_counts())

display(

    data[[

        "id",

        "frame",

        "filtered_x",

        "filtered_y",

        "speed_calc",

        "driver_behavior"

    ]].head(15)

)

# ============================================================

# STEP 14: SAVE RESULTS

# ============================================================

output_file = "driver_behavior_results.csv"

data.to_csv(output_file, index=False)

files.download(output_file)

print("\nProject execution completed!")
