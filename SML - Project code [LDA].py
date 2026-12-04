#!/usr/bin/env python
# coding: utf-8

# In[81]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from IPython.display import display

file_path = 'training_data_ht2026.csv'

# Data Loading and Preview Function
def load_and_preview_data(file_path):
    """
    Loads the dataset from the specified CSV file and prints the first few rows.

    Parameters:
    file_path (str): The path to the CSV file containing the dataset.
    """
    # loads the csv into a pandas DataFrame
    df = pd.read_csv(file_path, na_values='?', dtype={'ID': str}).dropna().reset_index(drop=True)
    '''
    na_values='?' tells pandas to treat '?' as a missing value
    dtype={'ID': str} specifies that the 'ID' column should be treated as strings, even if it contains numeric-looking values.
    .dropna() removes any rows with missing values.
    .reset_index(drop=True) assigns new consecutive row numbers.
    '''

    # inspects the dataset
    df.info()
    display(df.head(), df.describe(), df['increase_stock'].value_counts())

    return df

def get_cv():
    """
    Returns a common cross-validation configuration
    for all classification models.

    Returns:
        StratifiedKFold: Stratified 5-fold cross-validation
        with a fixed random seed.
    """

    return StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

def feature_extraction(df):
    """
    Extracts features from the dataset, including encoding cyclical features.  

    Parameters:
    df (pd.DataFrame): The input DataFrame containing the data.
    Returns:
    df_features (pd.DataFrame): The DataFrame with extracted features.
    """
    # encode cyclical features (hour_of_day, day_of_week, month)
    df_features = df.copy()

    cyclical_features = {
        'hour_of_day': 24,
        'day_of_week': 7,
        'month': 12
    }

    for feature, period in cyclical_features.items():

        df_features[f'{feature}_sin'] = np.sin(
            2 * np.pi * df[feature] / period
        )

        df_features[f'{feature}_cos'] = np.cos(
            2 * np.pi * df[feature] / period
        )

    numerical_features = [
        'temp',
        'dew',
        'humidity',
        'precip',
        'windspeed',
        'cloudcover',
        'visibility'
    ]

    categorical_features = [
        'holiday',
        'weekday',
        'summertime'
    ]

    cyclical_features = [
        'hour_of_day_sin',
        'hour_of_day_cos',
        'day_of_week_sin',
        'day_of_week_cos',
        'month_sin',
        'month_cos'
    ]

    features = [numerical_features, categorical_features, cyclical_features]

    return df_features, features

def split_dataset(file_path, target='increase_stock'):
    """
    Splits the dataset into training, test and evaluation sets.

    Parameters:
    file_path (str): The path to the CSV file containing the dataset.
    target (str): The name of the target variable in the dataset.

    Returns:
    x_train (DataFrame): Training input features.
    x_val (DataFrame): Validation input features.
    y_train (Series): Training target variable.
    y_val (Series): Validation target variable.
    features (list): List of feature names.

    features : list of list of str
        Feature names grouped in the following order:

        - features[0]: Numerical features.
        - features[1]: Categorical features.
        - features[2]: Cyclical features.
    """

    df = load_and_preview_data(file_path)

    df_features, features = feature_extraction(df)

    # Sum all the features into a single list
    features_sum = [feature for sublist in features for feature in sublist]

    # Stratification keeps both low and high demand represented in each split. Split is 80/20. 
    df_train, df_val = train_test_split(df_features, test_size=0.2, stratify=df_features[target], random_state=42) 

    # Separate the input fetures.
    x_train, x_val = df_train[features_sum], df_val[features_sum] # input measurments
    y_train, y_val = df_train[target], df_val[target] # classes to predict

    print(f'Training: {len(df_train)}; val: {len(df_val)}')

    return x_train, x_val, y_train, y_val, features

x_train, x_val, y_train, y_val, features = split_dataset(file_path)


# In[96]:


from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import balanced_accuracy_score


# ----------------------
# Training the LDA model
# ----------------------

lda = LinearDiscriminantAnalysis()
lda.fit(x_train, y_train)                                                       # Fitting our training data
y_pred_lda = lda.predict(x_val)                                                 # Prediction for x_val ==> what will y_val be?

print(f"Accuracy: {accuracy_score(y_val, y_pred_lda):.2%}")                     # (TP + TN)/(TP + TN + FP + FN)
print(f"Balanced accuracy: {balanced_accuracy_score(y_val, y_pred_lda):.2%}")   # (True positive rate + true negative rate)/2
print(f"\nConfusion Matrix:\n {confusion_matrix(y_val, y_pred_lda)}")
print(f"\nClassification Report:\n {classification_report(y_val, y_pred_lda)}") # Precision, recall, f1-score


# Precision = how many positive predicitions are actually true? TP/(TP + FP)
# Recall/sensitivity/TPR = how many of the actual positives were correctly identified? TP/(TP + FN) 
# F1-score = harmonic mean of precision & recall = 2*(Precision*Recall)/(Precision + Recall)


# ----------------------
# Cross validation
# ----------------------

lda = LinearDiscriminantAnalysis()
cv = get_cv()
scores = cross_val_score(lda, x_train, y_train, cv=cv, scoring='balanced_accuracy')

print(f"\nCV scores: {scores}")                                                 # 5 folds, accuracy for each fold
print(f"Mean CV score: {scores.mean():.3f}")  
print(f"Standard deviation: {scores.std():.3f}")                                # Performance varies between fold, hence std = 0.049

# Results are: TP = 34, TN = 243, FP = 19, FN = 24


# ----------------------
# Grid search
# ----------------------

param_grid = {'solver': ['lsqr', 'eigen'], 'shrinkage': [None, 'auto', 0.1, 0.5, 0.9]}
grid_search = GridSearchCV(estimator=lda, param_grid=param_grid, cv=get_cv(), scoring='balanced_accuracy')

grid_search.fit(x_train, y_train)
y_pred_grid = grid_search.predict(x_val)
    
best_model = grid_search.best_estimator_
accuracy_grid = accuracy_score(y_val, y_pred_grid)
balanced_accuracy_grid = balanced_accuracy_score(y_val, y_pred_grid)

print(f"\nValidation accuracy: {accuracy_grid:.2%}")
print(f"Validation balanced accuracy: {balanced_accuracy_grid:.2%}")
print(f"Best parameters (balanced accuracy): {grid_search.best_params_} {grid_search.best_score_:.2%}")


# In[7]:


import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.linewidth": 1.2,
    "axes.labelsize": 13,
    "axes.titlesize": 16,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "legend.frameon": False
})


# In[87]:


from sklearn.metrics import roc_curve, roc_auc_score

lda = LinearDiscriminantAnalysis()
lda.fit(x_train, y_train)  

# Probability estimates for class predictions
y_prob_lda = lda.predict_proba(x_val)[:, 0]                                         # Selecting the first column

fpr, tpr, thresholds = roc_curve(y_val, y_prob_lda, pos_label='high_bike_demand')   # ROC curve, we assign the high demand a positive label 

# Plotting
plt.plot(fpr, tpr, label='LDA', color='slateblue')
plt.plot([0, 1], [0, 1], '--', label='Random classifier', color='mediumseagreen')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(alpha=0.5)

# Calculating AUC score 
auc = roc_auc_score(y_val, 1 - y_prob_lda, labels=lda.classes_, multi_class='raise') # AUC = 1 is a perfect model
print(f"AUC score: {auc:.3f}")

# AUC is 0.878 ==> relatively close to 1 

