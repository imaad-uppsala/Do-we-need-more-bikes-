import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from IPython.display import display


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
        'snowdepth', # Maybe remove, as it is very few non-zero values
        'windspeed',
        'cloudcover',
        'visibility'
    ]

    categorical_features = [
        'holiday',
        'weekday',
        'summertime',
        'snow' # Remove, as it is always 0.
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