# Smart Traffic Flow Prediction System

## 1. Introduction

The Smart Traffic Flow Prediction System is a machine learning-based project designed to predict traffic conditions using historical traffic data. It uses Kalman Filtering to reduce noise in traffic measurements and a Dynamic Bayesian Network (DBN)-style temporal model to predict future traffic flow.

The system also simulates an adaptive traffic signal mechanism based on predicted traffic conditions.

## 2. Objectives

- To analyze historical traffic data.
- To reduce noise in traffic readings using the Kalman Filter.
- To classify traffic conditions into Low, Medium, and High.
- To predict future traffic flow using a temporal Bayesian model.
- To evaluate prediction performance.
- To recommend traffic signal timing based on predicted traffic conditions.

## 3. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Google Colab

## 4. Dataset

**Dataset:** Kaggle Traffic Prediction Dataset

The dataset contains traffic information such as:
- Date and Time
- Number of Vehicles
- Junction Information (if available)

## 5. Algorithms Used

### Kalman Filter
Used to reduce noise in traffic measurements and produce smoother traffic readings.

### Dynamic Bayesian Network (DBN)-Style Temporal Model
Used to estimate traffic-state transition probabilities and predict the next traffic condition.

## 6. Traffic Classification

The system classifies traffic into three categories:

- Low Traffic
- Medium Traffic
- High Traffic

## 7. Adaptive Traffic Signal Simulation

The system recommends green signal duration based on predicted traffic conditions:

- Low Traffic – 20 seconds
- Medium Traffic – 40 seconds
- High Traffic – 60 seconds

## 8. Model Evaluation

The project evaluates prediction performance using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Classification Accuracy
- Classification Report

## 9. Output

The project generates the following outputs:

- Original and Kalman-filtered traffic graph
- Actual versus predicted traffic graph
- Predicted traffic condition distribution
- Traffic classification results
- Recommended green signal duration
- `smart_traffic_prediction_results.csv`

## 10. Conclusion

The Smart Traffic Flow Prediction System demonstrates how Kalman Filtering and a Dynamic Bayesian Network-style temporal model can be used to analyze traffic patterns and predict traffic flow. The project also demonstrates how predicted traffic conditions can support adaptive traffic signal timing.

## 11. Project Files

- `Smart_Traffic_Flow_Prediction.py` – Python source code
- `smart_traffic_prediction_results.csv` – Prediction results
- `Output/` – Output screenshots
- `Dataset/` – Dataset files, if included
