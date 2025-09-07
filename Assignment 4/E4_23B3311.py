import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, recall_score, f1_score, precision_score, roc_auc_score
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize, StandardScaler

def split_data(data):
    X = data.drop('y', axis=1)
    y = data['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    return [X_train, X_test, y_train, y_test]

def evaluate_model(algorithm_name, data_split, y_true, y_pred, y_prob=None):
    results = {'Algorithm': algorithm_name, 'Data_Split': data_split}

    # Accuracy
    results['Accuracy'] = accuracy_score(y_true, y_pred)

    # Precision, Recall, F1-score (per class)
    precision_per_class = precision_score(y_true, y_pred, average=None)
    recall_per_class = recall_score(y_true, y_pred, average=None)
    f1_per_class = f1_score(y_true, y_pred, average=None)

    for i, (prec, rec, f1) in enumerate(zip(precision_per_class, recall_per_class, f1_per_class)):
        results[f'Precision_Class_{i + 1}'] = prec
        results[f'Recall_Class_{i + 1}'] = rec
        results[f'F1_Class_{i + 1}'] = f1

    results['Precision_avg'] = precision_score(y_true, y_pred, average='weighted')
    results['Recall_avg'] = recall_score(y_true, y_pred, average='weighted')
    results['F1_avg'] = f1_score(y_true, y_pred, average='weighted')

    # AUC score
    if y_prob is not None:
        try:
            auc_per_class = roc_auc_score(y_true, y_prob, average=None, multi_class='ovr')
            # Handle NaN AUC values gracefully
            auc_per_class = [auc if not np.isnan(auc) else 0 for auc in auc_per_class]
            for i, auc in enumerate(auc_per_class):
                results[f'AUC_Class_{i + 1}'] = auc
            results['AUC_avg'] = np.mean(auc_per_class)  # Take average ignoring NaN
        except ValueError as e:
            # Catch errors due to missing classes
            results['AUC_avg'] = None
    else:
        results['AUC_avg'] = None

    return results
    
def plot_decision_boundary(algorithm, X, y, ax, resolution=100, title=None):
    X = X.values
    y = y.values

    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))

    # Predict on the grid
    Z = algorithm.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot the decision boundary
    ax.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.7)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.RdYlBu)

    if title:
        ax.set_title(title)

def plot_multiclass_ROC(algorithm_name, algorithm, X, y, axs):
    # Binarizing y as the data is an example of multiclassification
    y_bin = label_binarize(y, classes=np.unique(y))

    #splitting the data again, using y_bin instead of y
    X_train, X_test, y_train, y_test = train_test_split(X, y_bin, test_size=0.25, random_state=0)

    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training the model using the scaled data
    algorithm.fit(X_train_scaled, np.argmax(y_train, axis=1))

    # Function to compute ROC curve and ROC AUC
    def compute_roc_curve(actual, predicted):
        false_positive_rate = dict()
        true_positive_rate = dict()
        roc_auc_value = dict()

        for i in range(4):
            false_positive_rate[i], true_positive_rate[i], _ = roc_curve(actual[:, i], predicted[:, i])
            roc_auc_value[i] = auc(false_positive_rate[i], true_positive_rate[i])

        # Macro-average ROC curve and AUC
        false_positive_rate["macro"], true_positive_rate["macro"], _ = roc_curve(actual.ravel(), predicted.ravel())
        roc_auc_value["macro"] = auc(false_positive_rate["macro"], true_positive_rate["macro"])

        return false_positive_rate, true_positive_rate, roc_auc_value

    # Predict probabilities for training and test data
    y_train_probs_scaled = algorithm.predict_proba(X_train_scaled)
    y_test_probs_scaled = algorithm.predict_proba(X_test_scaled)

    # Compute ROC curves and AUC values for training and test sets
    fpr_train, tpr_train, roc_auc_train = compute_roc_curve(y_train, y_train_probs_scaled)
    fpr_test, tpr_test, roc_auc_test = compute_roc_curve(y_test, y_test_probs_scaled)

    # Plot ROC curve for training data
    axs[1].plot(fpr_train["macro"], tpr_train["macro"], color='blue', lw=2, label=f'Train ROC (area = {roc_auc_train["macro"]:.5f})')
    axs[1].plot([0, 1], [0, 1], 'k--')
    axs[1].set_xlabel('False Positive Rate')
    axs[1].set_ylabel('True Positive Rate')
    axs[1].set_title(f'{algorithm_name} Train ROC Curve')
    axs[1].legend(loc='lower right')

    # Plot ROC curve for test data
    axs[2].plot(fpr_test["macro"], tpr_test["macro"], color='red', lw=2, label=f'Test ROC (area = {roc_auc_test["macro"]:.5f})')
    axs[2].plot([0, 1], [0, 1], 'k--')
    axs[2].set_xlabel('False Positive Rate')
    axs[2].set_ylabel('True Positive Rate')
    axs[2].set_title(f'{algorithm_name} Test ROC Curve')
    axs[2].legend(loc='lower right')

    plt.tight_layout()
    plt.show()
 
 


V0 = pd.read_csv('/Users/sahanaj/Coding Projects/DS_203/Assignment 4/clusters-4-v0.csv')
V1 = pd.read_csv('/Users/sahanaj/Coding Projects/DS_203/Assignment 4/clusters-4-v1.csv')
V2 = pd.read_csv('/Users/sahanaj/Coding Projects/DS_203/Assignment 4/clusters-4-v2.csv')

datasets = {
    'Dataset1': V0,
    'Dataset2': V1,
    'Dataset3': V2
}

algorithms = {
    'Logistic_Regression': LogisticRegression(),
    'SVC_linear': SVC(kernel='linear', probability=True),
    'SVC_rbf': SVC(kernel='rbf', probability=True),
    'RandomForest_1': RandomForestClassifier(min_samples_leaf=1),
    'RandomForest_3': RandomForestClassifier(min_samples_leaf=3),
    'RandomForest_5': RandomForestClassifier(min_samples_leaf=5),
    'NeuralNetwork_1': MLPClassifier(hidden_layer_sizes=(5)),
    'NeuralNetwork_2': MLPClassifier(hidden_layer_sizes=(5, 5)),
    'NeuralNetwork_3': MLPClassifier(hidden_layer_sizes=(5, 5, 5)),
    'NeuralNetwork_4': MLPClassifier(hidden_layer_sizes=(10))
}

all_results = []

for dataset_name, data in datasets.items():
    X = data.drop('y', axis=1)
    y = data['y']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

    title_row = {'Algorithm': dataset_name}
    all_results.append(title_row)
    # Plotting the histogram
    X.hist(bins=50, figsize=(10, 5))
    plt.suptitle("Feature Distributions for Dataset")
    plt.show()

    # Correlation between x1 and x2
    sns.pairplot(data, hue='y')
    plt.suptitle("Pair Plot for Dataset", y=1.02)
    plt.show()

    dataset_results = []

    # Perform classification for each algorithm
    for algorithm_name, algorithm in algorithms.items():
        # Train the model
        algorithm.fit(X_train, y_train)

        # Predict on train and test sets
        y_train_pred = algorithm.predict(X_train)
        y_test_pred = algorithm.predict(X_test)

        if hasattr(algorithm, "predict_proba"):
            y_train_prob = algorithm.predict_proba(X_train)
            y_test_prob = algorithm.predict_proba(X_test)
        else:
            y_test_prob = algorithm.decision_function(X_test)
            y_train_prob = algorithm.decision_function(X_train)


        # Evaluate on datasets
        train_results = evaluate_model(algorithm_name, 'Train', y_train, y_train_pred, y_train_prob)
        dataset_results.append(train_results)
        test_results = evaluate_model(algorithm_name, 'Test', y_test, y_test_pred, y_test_prob)
        dataset_results.append(test_results)

        #plotting Decision Boundary and ROC Curves
        n_classes = len(np.unique(y_train))

        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        
        plot_decision_boundary(algorithm, X, y, axs[0], title=f"{algorithm_name} - Decision Boundary ")

        y_train_bin = label_binarize(y_train, classes=np.arange(n_classes))
        y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))

        if y_test_prob.ndim == 2 and y_test_prob.shape[1] == n_classes:
            plot_multiclass_ROC(algorithm_name, algorithm, X, y, axs)
        else:
            #placeholder in case AUC is not possible 
            axs[1].text(0.5, 0.5, 'No Probabilities Available for Train', fontsize=12, ha='center')
            axs[2].text(0.5, 0.5, 'No Probabilities Available for Test', fontsize=12, ha='center')
        


    all_results.extend(dataset_results)

results_df = pd.DataFrame(all_results)

# Reorder columns based on metrics and classes
ordered_columns = ['Algorithm', 'Data_Split', 'Accuracy']
class_count = len(np.unique(y))

available_columns = results_df.columns

# Only reorder the columns that exist in the DataFrame
for metric in ['Precision', 'Recall', 'F1', 'AUC']:
    for i in range(1, class_count + 1):
        col = f'{metric}_Class_{i}'
        if col in available_columns:
            ordered_columns.append(col)
    avg_col = f'{metric}_avg'
    if avg_col in available_columns:
        ordered_columns.append(avg_col)

# Final DataFrame with reordered columns
final_results_df = results_df[ordered_columns]
final_results_df.to_csv('model_metrics_datasets.csv', index=False)


