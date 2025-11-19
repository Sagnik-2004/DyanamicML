import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, LeaveOneOut
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
import time
import os
import warnings
from joblib.externals.loky import cpu_count
import sys

# Set environment variable for logical cores and suppress warnings globally
os.environ["LOKY_MAX_CPU_COUNT"] = str(cpu_count())
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")


# Set a global random seed for reproducibility
np.random.seed(42)

# Start the timer for preprocessing and setup
start_time_pre_loop1 = time.time()

# Load the dataset
df = pd.read_csv("data.csv")

# Data Preprocessing
df.drop(['Unnamed: 32', 'id'], axis=1, inplace=True)
df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
if df.isnull().sum().any():
    df.fillna(df.median(), inplace=True)

# Count occurrences of each label before augmentation
original_counts = df['diagnosis'].value_counts()
print("Original Label Counts:")
print(original_counts)

# Feature scaling
scaler = StandardScaler()
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']
X_scaled = scaler.fit_transform(X)

# Feature Engineering: Polynomial Features
poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
X_poly = poly.fit_transform(X_scaled)

# Outlier detection and removal
from sklearn.ensemble import IsolationForest
iso = IsolationForest(contamination=0.1, random_state=42)  # Set random_state for reproducibility
yhat = iso.fit_predict(X_poly)
mask = yhat != -1
X_poly, y = X_poly[mask, :], y[mask]

# Handle class imbalance with SMOTE (set random_state for reproducibility)
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_poly, y)

# Count occurrences of each label after augmentation
augmented_counts = pd.Series(y_resampled).value_counts()
print("\nAugmented Label Counts:")
print(augmented_counts)

# End the timer for preprocessing and setup
end_time_pre_loop1 = time.time()
time_pre_loop1 = end_time_pre_loop1 - start_time_pre_loop1

def runmodel(ch):
    match ch:
        case '1':
            
            print("Running Model__!!")
            
            # Split Ratios
            split_ratios = [(0.75, 0.25),]

            # Feature selection methods
            feature_selection_methods = {
                "Univariate": SelectKBest(f_classif, k=20),
            }

            # Function to evaluate model performance
            def evaluate_model(model, X_train, y_train, X_test, y_test):

                y_test_pred = model.predict(X_test)

                # Convert predictions to binary labels if necessary
                if hasattr(model, "predict_proba"):
                    y_pred = (model.predict_proba(X_test)[:, 1] > 0.5).astype(int)
                elif hasattr(model, "decision_function"):
                    y_pred = (model.decision_function(X_test) > 0.5).astype(int)
                elif len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
                    y_pred = np.argmax(y_pred, axis=1)
                else:
                    y_pred = y_pred.astype(int)

                # Ensure that y_test is in binary format
                y_test = y_test.astype(int)

                # Training predictions and metrics
                y_train_pred = model.predict(X_train)
                y_train_prob = model.predict_proba(X_train)
                train_accuracy = accuracy_score(y_train, y_train_pred)
                train_log_loss = log_loss(y_train, y_train_prob)

                # Test predictions and metrics
                y_test_pred = model.predict(X_test)
                y_test_prob = model.predict_proba(X_test)
                test_accuracy = accuracy_score(y_test, y_test_pred)
                test_log_loss = log_loss(y_test, y_test_prob)

                precision = precision_score(y_test, y_pred, zero_division=1)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)

                return train_accuracy, train_log_loss, test_accuracy, test_log_loss, precision, recall, f1

            # Function to train and evaluate a model with different cross-validation methods
            def train_evaluate_model(ModelClass, param_grid, X, y, tuning_method):
                results= []
                cross_validation_methods = {
                    "Leave-One-Out": LeaveOneOut(),
                }

                for name, cv in cross_validation_methods.items():
                    
                    for train_size, test_size in split_ratios:
                        
                        start_time_loop = time.time()

                        # Set random_state for reproducibility
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

                        if tuning_method == 'grid':
                            search = GridSearchCV(ModelClass(), param_grid=param_grid, cv=cv, scoring='accuracy')
                        search.fit(X_train, y_train)
                        best_model = search.best_estimator_
                        best_model = CalibratedClassifierCV(estimator=best_model)
                        best_model.fit(X_train, y_train)

                        train_accuracy, train_log_loss, test_accuracy, test_log_loss, precision, recall, f1 = evaluate_model(best_model, X_train, y_train, X_test, y_test)

                        end_time_loop = time.time()
                        time_loop = end_time_loop - start_time_loop

                        # Initialize loop_flops
                        loop_flops = 0

                        # Compute FLOPs within the loop
                        n_cv_train_samples = X_train.shape[0]
                        n_cv_test_samples = X_test.shape[0]
                        loop_flops += 2 * X_train.shape[1] * (n_cv_train_samples + n_cv_test_samples)

                        # Add FLOPs for feature selection
                        if hasattr(fs_method, 'transform'):
                            n_fs_samples = X_train.shape[0]
                            n_fs_features = X_train.shape[1]
                            loop_flops += 2 * n_fs_features * n_fs_samples

                        # Convert elapsed time to HH:MM:SS format
                        pre_loop_time_str = time.strftime("%H:%M:%S", time.gmtime(time_pre_loop))
                        loop_time_str = time.strftime("%H:%M:%S", time.gmtime(time_loop))
                        total_time_str = time.strftime("%H:%M:%S", time.gmtime(time_pre_loop + time_loop))

                        # Append results to the list
                        results.append({
                            'Split_Ratio': test_size,
                            'Cross-Validation Method': name,
                            'Feature Selection Method': fs_name,
                            'Tuning Method': tuning_method,
                            'Train Accuracy': train_accuracy,
                            'Train Log Loss': train_log_loss,
                            'Test Accuracy': test_accuracy,
                            'Test Log Loss': test_log_loss,
                            'FLOPs (Pre-Loop)': pre_loop_flops,
                            'FLOPs (Loop)': loop_flops,
                            'Total FLOPs': pre_loop_flops + loop_flops,
                            'Execution Time (Pre-loop)': pre_loop_time_str,
                            'Execution Time (Loop)': loop_time_str,
                            'Total Execution Time': total_time_str
                        })

                # Create a DataFrame from the results
                pd.set_option('display.max_rows', 300)
                pd.set_option('display.width', 3000)
                pd.set_option('display.max_columns', 20)

                results_df = pd.DataFrame(results)
                print(results_df)

            # Define parameter grids
            param_grid_lr = {
                'C': [0.1, 1, 10],
                'solver': ['newton-cg', 'lbfgs', 'liblinear'],
                'max_iter': [1000, 2000, 3000]
            }

            tuning_methods = ['grid',]

            for fs_name, fs_method in feature_selection_methods.items():

                print(f"Evaluating with Feature Selection: {fs_name}")

                start_time_pre_loop2=time.time()
                # Apply feature selection method
                X_fs = fs_method.fit_transform(X_resampled, y_resampled)
                # End the timer for preprocessing and setup
                end_time_pre_loop2 = time.time() 
                time_pre_loop2 = end_time_pre_loop2 - start_time_pre_loop2

                time_pre_loop=time_pre_loop1+time_pre_loop2

                for tuning_method in tuning_methods:
                    print(f"Using Hyperparameter Tuning Method: {tuning_method}")

                    # Calculate FLOPs for preprocessing and setup
                    n_pre_samples = X.shape[0]
                    n_pre_features = X.shape[1]
                    pre_loop_flops = 2 * n_pre_features * n_pre_samples
                    
                    train_evaluate_model(LogisticRegression, param_grid_lr, X_fs, y_resampled, tuning_method=tuning_method)
        case _:
            print("Wrong Parameter Passed !!")
if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python ml_code.py <model>")
    else:
        runmodel(sys.argv[1])