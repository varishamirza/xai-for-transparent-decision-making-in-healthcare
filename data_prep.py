import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Print current working directory for debugging
print("Current working directory:", os.getcwd())

# Load dataset with error handling
try:
    # Load without header as the CSV has no column names
    data = pd.read_csv('heart_disease.csv', na_values='?', header=None)
    # Assign standard column names for the UCI Heart Disease dataset
    data.columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print("Error: 'heart_disease.csv' not found. Please check the file path.")
    exit()
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# Check if data is loaded
if data.empty:
    print("Error: Dataset is empty. Please verify the CSV file.")
    exit()

# Print column names to verify
print("Available columns:", data.columns.tolist())

data.fillna(data.median(), inplace=True) # Fill missing with median
print("Missing values filled with median.")

# Features and target
# The target column is 'num' as per the dataset structure
target_column = 'num'  # This should now exist after assigning columns
if target_column not in data.columns:
    print(f"Error: Target column '{target_column}' not found in the dataset. Please check the column names.")
    exit()
X = data.drop(target_column, axis=1) # Target column is the one to drop from features
y = data[target_column].apply(lambda x: 1 if x > 0 else 0) # Binary classification
print("Features and target prepared.")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Data split into training and test sets.")

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Features scaled.")

# Save processed data (optional)
pd.DataFrame(X_train).to_csv('X_train.csv', index=False)
pd.DataFrame(y_train).to_csv('y_train.csv', index=False)
pd.DataFrame(X_test).to_csv('X_test.csv', index=False)
pd.DataFrame(y_test).to_csv('y_test.csv', index=False)
print("Processed data saved to CSV files.")

print("Data prepared and split!")