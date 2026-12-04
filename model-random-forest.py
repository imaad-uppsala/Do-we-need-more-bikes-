from split_dataset import split_dataset, get_cv
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from sklearn.metrics import confusion_matrix, make_scorer
import pandas as pd
import matplotlib.pyplot as plt

# Load the data and split it into training and validation sets
x_train, x_val, y_train, y_val, features = split_dataset('training_data_ht2026.csv')

# The metric our group agreed on: F1 for the high demand class
f1_high = make_scorer(f1_score, pos_label='high_bike_demand')


# Function that prints the metrics we agreed on for a model
def evaluate(name, y_pred):
    f1 = f1_score(y_val, y_pred, pos_label='high_bike_demand', zero_division=0)
    acc = accuracy_score(y_val, y_pred)
    bal_acc = balanced_accuracy_score(y_val, y_pred)

    print(name)
    print('F1 (high demand):', round(f1, 3))
    print('Accuracy:', round(acc, 3))
    print('Balanced accuracy:', round(bal_acc, 3))
    print(confusion_matrix(y_val, y_pred, labels=['high_bike_demand', 'low_bike_demand']))
    print()


# 1. Baseline model: always predicts the most common class
baseline_model = DummyClassifier(strategy='most_frequent')
baseline_model.fit(x_train, y_train)
evaluate('Baseline', baseline_model.predict(x_val))

# 2. Random forest with default settings
default_model = RandomForestClassifier(n_estimators=500, random_state=42)
default_model.fit(x_train, y_train)
evaluate('Random forest (default)', default_model.predict(x_val))

# 3. Tune the random forest with grid search
param_grid = {
    'max_features': ['sqrt', 0.5, None],
    'min_samples_leaf': [1, 2, 3],
    'class_weight': [None, 'balanced']
}

search = GridSearchCV(default_model, param_grid, scoring=f1_high, cv=get_cv(), n_jobs=-1)
search.fit(x_train, y_train)

print('Best parameters:', search.best_params_)
print()

tuned_model = search.best_estimator_
evaluate('Random forest (tuned)', tuned_model.predict(x_val))

# 4. Plot which features the tuned model uses the most
importances = pd.Series(tuned_model.feature_importances_, index=x_train.columns)
importances.sort_values().plot.barh()

plt.title('Feature importance (tuned random forest)')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()