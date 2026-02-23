import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

# Define column names (based on the NSL-KDD dataset)
column_names = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login', 'count', 'srv_count',
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate',
    'label'
]

# Load the training and testing datasets
train_data = pd.read_csv(r'C:\Users\saads\PycharmProjects\TICE 2\Data\KDDTest+.txt', header=None, names=column_names)
test_data = pd.read_csv(r'C:\Users\saads\PycharmProjects\TICE 2\Data\KDDTrain+.txt', header=None, names=column_names)

# Check unique labels in the dataset
print("Unique labels in training data:", train_data['label'].unique())
print("Unique labels in testing data:", test_data['label'].unique())

# Initialize LabelEncoders for each categorical feature
categorical_features = ['protocol_type', 'service', 'flag', 'label']
encoders = {}  # To store LabelEncoders for each feature

# Fit and transform 'label' separately to ensure all classes are included
label_le = LabelEncoder()
combined_labels = pd.concat([train_data['label'], test_data['label']])
label_le.fit(combined_labels)
encoders['label'] = label_le

# Transform labels in both datasets
train_data['label'] = label_le.transform(train_data['label'])
test_data['label'] = label_le.transform(test_data['label'])

# Assuming the normal class is represented by the integer 0 in the encoded labels
# Update this value based on your dataset's actual normal class
normal_label_encoded = 0  # Update this value if your normal class is different

# Fit and transform other categorical features
for feature in categorical_features:
    if feature == 'label':
        continue  # Skip since we've already handled 'label'
    combined_data = pd.concat([train_data[feature], test_data[feature]])
    le = LabelEncoder()
    le.fit(combined_data)
    encoders[feature] = le
    train_data[feature] = le.transform(train_data[feature])
    test_data[feature] = le.transform(test_data[feature])

# Separate features and labels
X_train = train_data.drop('label', axis=1)
y_train = train_data['label']
X_test = test_data.drop('label', axis=1)
y_test = test_data['label']

# Ensure all data is numeric
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Handle NaN values
X_train = X_train.fillna(0)
X_test = X_test.fillna(0)

# Normalize numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize the model
model = IsolationForest(n_estimators=100, random_state=42, contamination='auto')

# Train the model
model.fit(X_train)

# Predict anomalies
y_pred = model.predict(X_test)

# Convert predictions to binary labels (1 for normal, -1 for anomaly)
y_pred = [1 if x == 1 else 0 for x in y_pred]

# Binarize test labels
y_test_binary = [1 if label != normal_label_encoded else 0 for label in y_test]

# Save the model
joblib.dump(model, 'isolation_forest_model.pkl')

# --- Visualization Code ---

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# 1. Class Distribution in Training Data
plt.figure(figsize=(12, 6))
sns.countplot(x=y_train, palette='viridis')
plt.title('Class Distribution in Training Data')
plt.xlabel('Class Label')
plt.ylabel('Count')
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# 2. Feature Correlation Heatmap
plt.figure(figsize=(20, 16))
corr = pd.DataFrame(X_train).corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# 3. Anomaly Scores vs. Labels
scores = model.decision_function(X_test)

# Create a scatter plot with different colors for normal and anomaly
plt.figure(figsize=(12, 6))
scatter = plt.scatter(range(len(scores)), scores, c=y_test_binary, cmap='RdYlGn', marker='o')
plt.colorbar(scatter, ticks=[0, 1], label='Class')
plt.axhline(0, color='black', linestyle='--', linewidth=0.8)  # Add a horizontal line at score 0

plt.title('Anomaly Scores vs. Labels')
plt.xlabel('Sample Index')
plt.ylabel('Anomaly Score')
plt.legend(handles=[
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label='Normal'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Anomaly')
])
plt.tight_layout()
plt.show()

# 4. Confusion Matrix Heatmap
cm = confusion_matrix(y_test_binary, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap='Blues')
plt.title('Confusion Matrix Heatmap')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks([0.5], ['Anomaly'])
plt.yticks([0.5], ['Anomaly'])
plt.tight_layout()
plt.show()

# 5. Feature Distribution by Class (using 'duration' as example)
plt.figure(figsize=(12, 6))
duration_index = column_names.index('duration')  # Get index of 'duration' feature

# Create a boxplot with different colors for each class
sns.boxplot(x=y_test_binary, y=X_test[:, duration_index], palette=['green', 'red'])
plt.title('Feature Distribution by Class (Duration)')
plt.xlabel('Class (0: Normal, 1: Anomaly)')
plt.ylabel('Duration')
plt.tight_layout()
plt.show()

# Evaluation Metrics
print("Classification Report:\n", classification_report(y_test_binary, y_pred, zero_division=0))