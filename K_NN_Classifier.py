import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.neighbors as skl_nb
from IPython.display import display
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    make_scorer, 
    f1_score,
    ConfusionMatrixDisplay
)

from split_dataset import split_dataset, get_cv

plt.rcParams['figure.figsize'] = (8, 5)
np.set_printoptions(precision=3)

def tunig_using_cross_validation(x_btrain, y_btrain, features):
    """
    Performs hyperparameter tuning for K-NN using cross-validation.

    Parameters:
    x_btrain (array-like): The training features.
    y_btrain (array-like): The training labels.

    Outputs:
    best_model (KNeighborsClassifier): The best K-NN model obtained from hyperparameter tuning
    best_k (int): The optimal number of neighbors (k) for the K-NN model.
    """
    # Define preprocessing for different feature types
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), features[0]),

        ('cat', OneHotEncoder(
            handle_unknown='ignore',
            drop='if_binary'
        ), features[1]),

        ('cyclic', 'passthrough', features[2])
    ])

    # Create the complete K-NN pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('knn', skl_nb.KNeighborsClassifier())
    ])

    ## Define hyperparameters to investigate
    max_k = int(np.sqrt(len(x_btrain))) # Set the maximum k to the square root of the number of training samples
    k_values = range(1, max_k + 1)

    param_grid = {'knn__n_neighbors': list(k_values)}

    ## Get the shared cross-validation configuration
    cv = get_cv()

    ## Perform hyperparameter tuning using cross-validation
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=make_scorer(f1_score, pos_label='high_bike_demand', zero_division=0),
        return_train_score=True,
        refit=True,
        n_jobs=-1
    )

    # Only use the training set for hyperparameter tuning
    grid_search.fit(x_btrain, y_btrain)
    
    best_k = grid_search.best_params_['knn__n_neighbors']

    print(f'Optimal number of neighbors: {best_k}')
    print(f'Best mean CV accuracy: {grid_search.best_score_:.2%}')

    best_model = grid_search.best_estimator_

    ## Extract cross-validation results
    results = pd.DataFrame(grid_search.cv_results_)

    mean_cv_accuracy = results['mean_test_score'].to_numpy()
    std_cv_accuracy = results['std_test_score'].to_numpy()
    mean_train_accuracy = results['mean_train_score'].to_numpy()

    best_std = results.loc[
        grid_search.best_index_, 'std_test_score'
    ]

    print(f'CV standard deviation: {best_std:.2%}')

    # Display results for every value of k
    display(results[[
        'param_knn__n_neighbors',
        'mean_train_score',
        'mean_test_score',
        'std_test_score',
        'rank_test_score'
    ]])

    ## Plot cross-validation results
    plt.figure()

    plt.plot(
        k_values,
        mean_cv_accuracy,
        marker='o',
        label='Mean CV accuracy'
    )

    plt.plot(
        k_values,
        mean_train_accuracy,
        linestyle='--',
        label='Mean training accuracy'
    )

    plt.fill_between(
        k_values,
        mean_cv_accuracy - std_cv_accuracy,
        mean_cv_accuracy + std_cv_accuracy,
        alpha=0.2,
        label='CV accuracy ± 1 standard deviation'
    )

    plt.axvline(
        best_k,
        color='red',
        linestyle='--',
        label=f'Optimal k = {best_k}'
    )

    plt.title('K-NN Accuracy for Different k Values')
    plt.xlabel('Number of Neighbors (k)')
    plt.ylabel('Accuracy')
    plt.xticks(list(k_values))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return best_model, best_k

def evaluate_model(best_model, best_k, x_val, y_val):
    """
    Evaluates the performance of the best K-NN model on the unseen validation set.

    Parameters:
    best_model (KNeighborsClassifier): The best K-NN model obtained from hyperparameter tuning.
    best_k (int): The optimal number of neighbors (k) for the K-NN model.
    x_val (array-like): The validation features.
    y_val (array-like): The validation labels.
    """

    ## Final evaluation on the unseen test set
    y_test_pred = best_model.predict(x_val)

    print('\nFinal model performance:')
    print(f'Optimal k: {best_k}')

    print(
        f'Test accuracy: '
        f'{accuracy_score(y_val, y_test_pred):.2%}'
    )

    print(
        f'Balanced test accuracy: '
        f'{balanced_accuracy_score(y_val, y_test_pred):.2%}'
    )

    print('\nClassification report:')
    print(classification_report(
        y_val, y_test_pred, zero_division=0
    ))

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_val,
        y_test_pred,
        cmap='Blues'
    )

    plt.title(f'K-NN Confusion Matrix (k = {best_k})')
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to load the dataset, perform K-NN classification with hyperparameter tuning
    and evaluation on the validation set.
    """

    file_path = "training_data_ht2026_Copy.csv"

    # Splits the dataset into test, training and evaluation sets
    x_train, x_val, y_train, y_val, features = split_dataset(file_path)

    # Finds the best value of k
    best_model, best_k = tunig_using_cross_validation(x_train, y_train, features)

    # Evaluates model performance on the unseen validation set
    evaluate_model(best_model, best_k, x_val, y_val)



if __name__ == '__main__':
    sys.exit(main())
