
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, balanced_accuracy_score, f1_score, make_scorer
    from sklearn.model_selection import cross_val_score, GridSearchCV
    
    # Our evaluation metric
    f1_high_demand = make_scorer(f1_score, pos_label='high_bike_demand')
    
    
    # ----------------------------------
    # Training the (original) LDA model
    # ----------------------------------
    
    lda = LinearDiscriminantAnalysis()
    lda.fit(x_train, y_train)                                                                          # Fitting our training data
    y_pred_lda = lda.predict(x_val)                                                                    # Prediction for x_val ==> what will y_val be?
    
    print(f"Accuracy: {accuracy_score(y_val, y_pred_lda):.2%}")                                        # (TP + TN)/(TP + TN + FP + FN)
    print(f"Balanced accuracy: {balanced_accuracy_score(y_val, y_pred_lda):.2%}")                      # (True positive rate + true negative rate)/2
    print(f"F1-score (high demand): {f1_score(y_val, y_pred_lda, pos_label='high_bike_demand'):.2%}")
    print(f"\nConfusion Matrix:\n {confusion_matrix(y_val, y_pred_lda)}")
    print(f"\nClassification Report:\n {classification_report(y_val, y_pred_lda)}")                    # Precision, recall, f1-score
    
    
    # Precision = how many positive predicitions are actually true? TP/(TP + FP)
    # Recall/sensitivity/TPR = how many of the actual positives were correctly identified? TP/(TP + FN) 
    # F1-score = harmonic mean of precision & recall = 2*(Precision*Recall)/(Precision + Recall)
    
    
    # ----------------------
    # Cross validation
    # ----------------------
    
    lda = LinearDiscriminantAnalysis()
    cv = get_cv()
    scores = cross_val_score(lda, x_train, y_train, cv=cv, scoring=f1_high_demand)
    
    print(f"\nCV scores: {scores}")                                                                     # 5 folds, accuracy for each fold
    print(f"Mean CV f1-score: {scores.mean():.3f}")  
    print(f"Standard deviation: {scores.std():.3f}")                                                    # Performance varies between fold, hence std = 0.049
    
    # Results are: TP = 34, TN = 243, FP = 19, FN = 24
    
    
    # ----------------------
    # Grid search 
    # ----------------------
    
    param_grid = {'solver': ['lsqr', 'eigen'], 'shrinkage': [None, 'auto', 0.1, 0.5, 0.9]}
    grid_search = GridSearchCV(estimator=lda, param_grid=param_grid, cv=get_cv(), scoring=f1_high_demand, n_jobs=-1)
    
    grid_search.fit(x_train, y_train)
    y_pred_grid = grid_search.predict(x_val)
    
    best_model = grid_search.best_estimator_
    
    print(f"\nValidation accuracy: {accuracy_score(y_val, y_pred_grid):.2%}")
    print(f"Validation balanced accuracy: {balanced_accuracy_score(y_val, y_pred_grid):.2%}")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV f1-score: {grid_search.best_score_:.2%}")
    print(f"Validation f1-score: {f1_score(y_val, y_pred_grid, pos_label='high_bike_demand'):.2%}")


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


    from sklearn.metrics import roc_curve, roc_auc_score
    
    # Probability estimates for class predictions
    best_model = grid_search.best_estimator_
    y_prob = best_model.predict_proba(x_val)[:, 0]                                  # Selecting the first column
    
    fpr, tpr, thresholds = roc_curve(y_val, y_prob, pos_label='high_bike_demand')   # ROC curve, we assign the high demand a positive label 
    
    # Plotting our tuned model
    plt.plot(fpr, tpr, label='LDA', color='slateblue')
    plt.plot([0, 1], [0, 1], '--', label='Random classifier', color='mediumseagreen')
    
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.5)
    
    # Calculating AUC score 
    auc = roc_auc_score(y_val, 1 - y_prob, labels=best_model.classes_, multi_class='raise') # AUC = 1 is a perfect model
    print(f"AUC score: {auc:.3f}")
    
    # AUC is 0.878 ==> relatively close to 1 

