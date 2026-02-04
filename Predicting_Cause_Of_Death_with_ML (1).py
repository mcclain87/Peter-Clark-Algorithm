#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

# Load the dataset
df = pd.read_csv("Cleaned_Lung_Cancer_dataset(1).csv")
df = df.drop('Days from Diagnosis to Treatment', axis=1)
df = df[(df['Cancer Cell Type'] != 'Not Lung Cancer') &
        (df['Cause of Death'] != 'Not Applicable') & 
        (df['Cause of Death'] != 'Unknown')]
df = df.reset_index(drop=True)

n_synth = 1000
synth_df = pd.DataFrame({col: np.random.choice(df[col].dropna(), size=n_synth, replace=True) for col in df.columns})

# Display sample rows
print(df.head())
df 


# In[2]:


from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Assume 'df' is the cleaned DataFrame from your setup

# Separate features (X) and target (y)
X = df.drop('Cause of Death', axis=1)
y = df['Cause of Death']

# One-Hot Encode all categorical features in X
# 'drop_first=True' helps avoid multicollinearity
X_encoded = pd.get_dummies(X, drop_first=True)

# Split the data into training and testing sets
# We use 'stratify=y' to ensure the train and test sets have the same proportion of
# each cause of death.
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.25, random_state=42, stratify=y
)

# Feature Scaling for Logistic Regression
# Scaling is crucial for Logistic Regression to ensure numerical features
# (like 'Age at Diagnosis' or 'Tumor Size (mm)') contribute fairly, but not strictly
# necessary for Gaussian Naive Bayes if data is roughly normally distributed.
scaler = StandardScaler()
# Fit scaler only on the training data and transform both sets
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[3]:


# Initialize and train the Logistic Regression model
# 'max_iter=1000' is increased for convergence on potentially large datasets
log_reg_model = LogisticRegression(
    multi_class='multinomial',  # Specify multi-class classification
    solver='lbfgs',             # Recommended solver for multinomial
    max_iter=1000,
    random_state=42
)

# Train on the SCALED data
log_reg_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_lr = log_reg_model.predict(X_test_scaled)


# In[4]:


# Initialize and train the Gaussian Naive Bayes model
# GNB does not require scaling, but it often helps, so we use the scaled data here
nb_model = GaussianNB()

# Train on the SCALED data
nb_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_nb = nb_model.predict(X_test_scaled)


# In[5]:


print("--- Logistic Regression Model Evaluation ---")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_lr))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))


# In[6]:


print("\n--- Gaussian Naive Bayes Model Evaluation ---")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_nb))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_nb))


# In[7]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
# For visualization (optional, but helpful)
import matplotlib.pyplot as plt
import seaborn as sns

# --- Assume 'df' is the cleaned DataFrame loaded successfully ---
# (You must run the data loading/cleaning steps from your first prompt first)

# 1. Separate features (X) and target (y)
X = df.drop('Cause of Death', axis=1)
y = df['Cause of Death']

# 2. One-Hot Encode Categorical Features
X_encoded = pd.get_dummies(X, drop_first=True)

# 3. Split the data (75% Train, 25% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.25, random_state=42, stratify=y
)

# 4. Initialize and Train the Random Forest Model
rf_clf = RandomForestClassifier(
    n_estimators=200,          # Use 200 trees for potentially better performance
    max_depth=10,              # Limit tree depth to prevent minor overfitting
    random_state=42,
    # Crucial for imbalanced data: weights classes inversely proportional
    # to their frequency in the training set.
    class_weight='balanced'
)

# Random Forest does NOT require feature scaling (unlike Logistic Regression/Naive Bayes)
rf_clf.fit(X_train, y_train)

# 5. Make predictions
y_pred_rf = rf_clf.predict(X_test)

# 6. Model Evaluation
print("--- Random Forest Classifier Evaluation ---")
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# 7. Visualize Confusion Matrix
cm = confusion_matrix(y_test, y_pred_rf)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=rf_clf.classes_, yticklabels=rf_clf.classes_)
plt.title('Random Forest Confusion Matrix')
plt.ylabel('Actual Cause of Death')
plt.xlabel('Predicted Cause of Death')
plt.savefig('rf_confusion_matrix.png')


# In[8]:


get_ipython().system('pip install xgboost')


# In[9]:


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- ASSUMPTION: Your original DataFrame is loaded as 'df' ---
# Example: df = pd.read_csv('your_data.csv') 

# 1. Define Features (X) and Target (y)
# (Adjust 'Cause of Death' if your column name is different)
y = df['Cause of Death']
X = df.drop('Cause of Death', axis=1)

# 2. FIX: One-Hot Encode the string (object) features in X
# This resolves the 'Invalid columns: object' ValueError
categorical_cols = X.select_dtypes(include=['object']).columns
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# 3. Encode the target variable (y) from strings to 0/1 integers
# This resolves the earlier 'Invalid classes inferred' ValueError
le = LabelEncoder()
y_encoded = le.fit_transform(y) 

# 4. Split the ENCODED data into train/test sets
X_train_xgb, X_test_xgb, y_train_xgb, y_test_xgb = train_test_split(
    X_encoded,          # Use the fully numerical feature set
    y_encoded,          # Use the 0/1 target set
    test_size=0.25, 
    random_state=42, 
    stratify=y_encoded
)

print(f"Features encoded and split complete.")
print(f"X_train_xgb shape: {X_train_xgb.shape}")


# In[10]:


import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, confusion_matrix

# Initialize the XGBoost Classifier
xgb_model = xgb.XGBClassifier(
    objective='binary:logistic', 
    use_label_encoder=False, 
    eval_metric='logloss', 
    random_state=42
)

# Train the model using the correctly defined and encoded variables
xgb_model.fit(X_train_xgb, y_train_xgb) 

# Make predictions
y_pred_xgb = xgb_model.predict(X_test_xgb)

# Evaluate the model
print("\n--- XGBoost Classification Report ---")
print(classification_report(y_test_xgb, y_pred_xgb))
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test_xgb, y_pred_xgb))


# In[11]:


import pickle

# Assuming 'xgb_model' is your trained XGBoost model instance
model_filename = 'xgb_model.pkl'

# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(xgb_model, file)

print(f"XGBoost model saved successfully to {model_filename}")


# In[12]:


from sklearn.metrics import roc_auc_score

# --- NOTE: Ensure the following data and models are defined in previous cells:
# X_test_scaled, y_test, X_test, X_test_xgb, y_test_xgb
# log_reg_model, nb_model, rf_clf, xgb_model
# ---

# 1. Logistic Regression (uses scaled features)
y_prob_lr = log_reg_model.predict_proba(X_test_scaled)[:, 1]
roc_auc_lr = roc_auc_score(y_test, y_prob_lr)

# 2. Gaussian Naive Bayes (uses scaled features)
y_prob_nb = nb_model.predict_proba(X_test_scaled)[:, 1]
roc_auc_nb = roc_auc_score(y_test, y_prob_nb)

# 3. Random Forest (uses unscaled features)
y_prob_rf = rf_clf.predict_proba(X_test)[:, 1]
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)

# 4. XGBoost (uses the separate encoded and split data, X_test_xgb)
y_prob_xgb = xgb_model.predict_proba(X_test_xgb)[:, 1]
roc_auc_xgb = roc_auc_score(y_test_xgb, y_prob_xgb)

# --- Print Results ---
print("### ROC AUC Score Comparison ###")
print(f"1. Logistic Regression: {roc_auc_lr:.4f}")
print(f"2. Gaussian Naive Bayes: {roc_auc_nb:.4f}")
print(f"3. Random Forest: {roc_auc_rf:.4f}")
print(f"4. XGBoost: {roc_auc_xgb:.4f}")


# In[16]:


model_filename = 'Logistic_Regression_model.pkl'
# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(log_reg_model, file)

print(f"Logistic Regression model saved successfully to {model_filename}")


# In[17]:


model_filename = 'Gaussian_Naive_Bayes_model.pkl'
# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(nb_model, file)

print(f"Gaussian Nauve Bayes model saved successfully to {model_filename}")


# In[18]:


model_filename = 'RandomForest_model.pkl'
# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(rf_clf, file)

print(f"Random Forest model saved successfully to {model_filename}")


# In[19]:


get_ipython().system('pip install lightgbm')


# In[20]:


import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score
import re

# Function to clean column names by replacing special characters with underscores
def clean_col_names(df):
    new_cols = {}
    for col in df.columns:
        # Replace special characters with underscores
        new_col = re.sub('[^A-Za-z0-9_]+', '_', col)
        new_cols[col] = new_col
    return df.rename(columns=new_cols)

# 1. Clean the column names in the XGBoost/LightGBM-ready data gradient boosting machine
X_train_lgbm = clean_col_names(X_train_xgb.copy())
X_test_lgbm = clean_col_names(X_test_xgb.copy())

# 2. Initialize and Train the LightGBM model
lgbm_model = lgb.LGBMClassifier(objective='binary', metric='binary_logloss', random_state=42)

# Train on the CLEANED and ENCODED data
lgbm_model.fit(X_train_lgbm, y_train_xgb) 

# 3. Make predictions
y_pred_lgbm = lgbm_model.predict(X_test_lgbm)
y_prob_lgbm = lgbm_model.predict_proba(X_test_lgbm)[:, 1] # Get probabilities for ROC AUC

# 4. Evaluate
print("--- LightGBM Evaluation ---")
print("\nClassification Report:\n", classification_report(y_test_xgb, y_pred_lgbm)) 
print(f"ROC AUC Score: {roc_auc_score(y_test_xgb, y_prob_lgbm):.4f}")


# In[21]:


from sklearn.metrics import confusion_matrix

# Make predictions (y_pred_lgbm was calculated in cell In [19])
# If y_pred_lgbm is not defined, run the training cell (In [19]) again:
# y_pred_lgbm = lgbm_model.predict(X_test_lgbm)

cm_lgbm = confusion_matrix(y_test_xgb, y_pred_lgbm)

print("--- LightGBM Confusion Matrix ---")
print(cm_lgbm)


# In[22]:


model_filename = 'LightGBM_model.pkl'
# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(lgbm_model, file)

print(f"LightGBM model saved successfully to {model_filename}")


# In[23]:


get_ipython().system('pip install catboost')


# In[34]:


from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import confusion_matrix

# --- Data Preparation Steps (Using un-encoded X, but the encoded y) ---

# 1. Define Features (X) and Target (y) using the original dataframes
X = df.drop('Cause of Death', axis=1) # Original X with string columns
# y_encoded was created in In [9] via LabelEncoder:
# le = LabelEncoder()
# y_encoded = le.fit_transform(y) 

# 2. Split the data using the original X and the encoded y
# NOTE: We use random_state=42 and stratify=y_encoded for consistency
X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
    X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)

# 3. Identify Categorical Features by column name
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

# 4. Initialize the CatBoost Classifier
cat_model = CatBoostClassifier(
    iterations=200,                # Match the n_estimators from Random Forest
    learning_rate=0.1,             # A standard, good starting point
    loss_function='Logloss',       # For binary classification (0/1 target)
    eval_metric='AUC',             # Use AUC for validation
    random_seed=42,
    # This is the crucial part for CatBoost:
    cat_features=categorical_features, 
    verbose=0,                     # Suppress training output for a cleaner notebook
    early_stopping_rounds=20       # Stop if AUC doesn't improve for 20 rounds
)

# 5. Train the model
print("Starting CatBoost Model Training...")
cat_model.fit(
    X_train_cat, 
    y_train_cat, 
    eval_set=(X_test_cat, y_test_cat),
    early_stopping_rounds=20
)
print("Model Training Complete.")

# 6. Make predictions and evaluate
y_pred_cat = cat_model.predict(X_test_cat)
y_prob_cat = cat_model.predict_proba(X_test_cat)[:, 1]

print("\n--- CatBoost Evaluation ---")
print("\nClassification Report:\n", classification_report(y_test_cat, y_pred_cat))
print(f"ROC AUC Score: {roc_auc_score(y_test_cat, y_prob_cat):.4f}")
cm_cat = confusion_matrix(y_test_cat, y_pred_cat)
print(cm_cat)



# In[27]:


model_filename = 'CatBoost_model.pkl'
# Open the file in binary write mode ('wb')
with open(model_filename, 'wb') as file:
    # Serialize and save the model object
    pickle.dump(cat_model, file)

print(f"CatBoost model saved successfully to {model_filename}")


# In[28]:


import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score
import numpy as np

# --- Data Variables (from previous cells) ---
# X_train_cat, X_test_cat, y_train_cat, y_test_cat
# categorical_features (defined using X.select_dtypes(include=['object']).columns.tolist())

# Check if categorical_features is defined, if not, define it
try:
    categorical_features
except NameError:
    # Assuming 'X' is the original feature DataFrame with object columns
    # Re-defining X using the base DataFrame 'df' and dropping the target
    X = df.drop('Cause of Death', axis=1)
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()


# 1. Define the parameter grid
param_grid = {
    'iterations': np.arange(100, 500, 50),     # Number of trees (100 to 450)
    'depth': np.arange(4, 11, 2),              # Tree depth (4, 6, 8, 10)
    'learning_rate': [0.01, 0.05, 0.1, 0.2],   # Step size
    'l2_leaf_reg': np.arange(1, 10, 2),        # L2 regularization (1, 3, 5, 7, 9)
    'random_seed': [42]
}

# 2. Initialize the CatBoost Classifier with fixed parameters
# We keep parameters related to model objective and categorical features fixed
cbc = CatBoostClassifier(
    loss_function='Logloss',
    eval_metric='AUC',
    cat_features=categorical_features,
    verbose=0, # Turn off verbose output during search
    early_stopping_rounds=30 # Allow a generous early stopping window
)

# 3. Initialize Randomized Search CV
# n_iter=20 means 20 random combinations will be tested
# scoring='roc_auc' tells it to optimize for the ROC AUC score
random_search = RandomizedSearchCV(
    estimator=cbc,
    param_distributions=param_grid,
    n_iter=20, # Number of parameter settings that are sampled
    scoring='roc_auc',
    cv=3,      # 3-fold cross-validation
    verbose=1,
    random_state=42,
    n_jobs=-1  # Use all available cores
)

# 4. Run the Search
print("Starting CatBoost Randomized Hyperparameter Search (20 iterations)...")
random_search.fit(X_train_cat, y_train_cat)
print("Search Complete.")

# 5. Get the best model and evaluate
best_cat_model = random_search.best_estimator_

print("\n--- Optimized CatBoost Evaluation ---")
print(f"Best Parameters Found: {random_search.best_params_}")

# Evaluate best model on the test set
y_prob_tuned = best_cat_model.predict_proba(X_test_cat)[:, 1]
roc_auc_tuned = roc_auc_score(y_test_cat, y_prob_tuned)

print(f"ROC AUC Score (Optimized): {roc_auc_tuned:.4f}")


# In[30]:


# --- Rerunning the Tuned CatBoost model on the ENCODED data ---
# We use the best parameters found in the previous Randomized Search:
best_params = {'iterations': 300, 'learning_rate': 0.05, 'depth': 8, 'l2_leaf_reg': 9, 'random_seed': 42}

# 1. Initialize the CatBoost Classifier with best parameters
# NOTE: We REMOVE the 'cat_features' parameter since the data is now fully numerical
best_cat_model_encoded = CatBoostClassifier(
    loss_function='Logloss',
    eval_metric='AUC',
    verbose=0,
    **best_params
)

# 2. Train the model on the ENCODED data (X_train_lgbm)
print("Retraining Tuned CatBoost on ENCODED data for Ensemble...")
best_cat_model_encoded.fit(X_train_lgbm, y_train_xgb)
print("Retraining Complete.")


# --- Rerunning the Ensemble Voting Classifier ---
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import roc_auc_score

# 3. Define the list of estimators with the new CatBoost model
estimators = [
    ('cat', best_cat_model_encoded), # Use the newly trained model on encoded data
    ('lgbm', lgbm_model),           # LightGBM model
    ('xgb', xgb_model)              # XGBoost model
]

# 4. Initialize and Fit the Soft Voting Classifier
soft_vote_clf = VotingClassifier(
    estimators=estimators,
    voting='soft',
    n_jobs=-1
)

# Use the ENCODED training data
soft_vote_clf.fit(X_train_lgbm, y_train_xgb)

# 5. Make predictions and evaluate on ENCODED test data
y_prob_soft = soft_vote_clf.predict_proba(X_test_lgbm)[:, 1]
roc_auc_soft = roc_auc_score(y_test_xgb, y_prob_soft)

print("\n--- Final Ensembled Evaluation (Soft Voting) ---")
print(f"Ensembled ROC AUC Score: {roc_auc_soft:.4f}")


# In[ ]:




