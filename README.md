 Network Intrusion Detection System Using Isolation Forest

 Overview

This project presents an anomaly-based Network Intrusion Detection System (NIDS) that leverages the **Isolation Forest** algorithm on the **NSL-KDD dataset**. The system is designed to detect network intrusions by identifying anomalous patterns in network traffic data.

 Key Features

- **Anomaly Detection**: Employs the Isolation Forest algorithm for unsupervised anomaly detection
- **Data Preprocessing**: Encompasses categorical encoding, missing value handling, and feature scaling
- **Comprehensive Visualizations**: Includes correlation heatmaps, anomaly score plots, confusion matrices, and feature distribution charts
- **Model Persistence**: Utilizes joblib to serialize and store trained models for future deployment
- **Performance Evaluation**: Produces detailed classification reports and confusion matrices


 Dataset

The project utilizes the **NSL-KDD dataset**, an enhanced iteration of the KDD'99 dataset widely adopted in network intrusion detection research.

Required Dataset Files
- `KDDTrain+.txt` — Training dataset
- `KDDTest+.txt` — Testing dataset

 Dataset Features *(41 features + 1 label)*
- **Basic features**: duration, protocol_type, service, flag, src_bytes, dst_bytes, and others
- **Content features**: hot, num_failed_logins, logged_in, num_compromised, and others
- **Traffic features**: count, srv_count, serror_rate, srv_serror_rate, and others
- **Host-based features**: dst_host_count, dst_host_srv_count, dst_host_same_srv_rate, and others
  

 Project Structure

| File/Directory | Description |
|---|---|
| `Tice Ai+ net.py` | Primary script with visualization support |
| `Tice Ai+ net 1.py` | Alternative/backup version |
| `isolation_forest_model.pkl` | Serialized trained model (auto-generated) |
| `Data/KDDTrain+.txt` | Training dataset |
| `Data/KDDTest+.txt` | Testing dataset |
| `README.md` | Project documentation |


 Output

Upon execution, the script will:

1. Train the Isolation Forest model on the provided dataset
2. Generate five visualization plots for analytical review
3. Serialize and save the trained model as `isolation_forest_model.pkl`
4. Output a comprehensive classification report including precision, recall, and F1-score

 Visualizations Generated

- **Class Distribution** — Illustrates the distribution of classes within the training data
- **Feature Correlation Heatmap** — Displays inter-feature correlations across all variables
- **Anomaly Scores vs. Labels** — Scatter plot mapping anomaly scores against class labels
- **Confusion Matrix** — Visual representation of model prediction performance
- **Feature Distribution** — Boxplot depicting the duration feature distribution by class


 System Workflow

1. **Data Loading**: Ingests the NSL-KDD dataset using a predefined column schema
2. **Preprocessing**: Applies label encoding for categorical variables, numeric conversion, NaN handling, and StandardScaler normalization
3. **Training**: Fits the Isolation Forest model on training data, treating all samples as nominal
4. **Prediction**: Detects anomalies in test data (*-1 = anomaly, 1 = normal*)
5. **Evaluation**: Benchmarks predictions against ground-truth labels for attack classification


 Performance Metrics

The system reports the following evaluation metrics:

- **Precision**: Accuracy of positive (anomaly) predictions
- **Recall**: Coverage of actual anomalous instances
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Breakdown of true/false positives and negatives
 Future Improvements

- Implement hyperparameter tuning for the Isolation Forest model
- Introduce cross-validation for more robust performance evaluation
- Explore alternative anomaly detection algorithms, such as One-Class SVM and Autoencoders
- Develop a real-time intrusion detection pipeline
- Incorporate feature importance analysis
- Apply data balancing techniques to address class imbalance
