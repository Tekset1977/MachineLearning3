import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt

# =====================
# LOAD AND PREPARE DATA
# =====================
data = pd.read_csv("cancer.csv")

# Drop unnecessary columns like ID and whitespace-only fields if present
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]
if 'id' in data.columns:
    data = data.drop(columns=['id'])

# Map diagnosis M=1 for malignant, B=0 for benign
data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})

X = data.drop(columns=['diagnosis'])
y = data['diagnosis']

# Split the data into 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =====================
# MODEL TRAINING SECTION
# =====================
models = {
    'SVM Linear': SVC(kernel='linear', random_state=42),
    'SVM Poly': SVC(kernel='poly', degree=3, random_state=42),
    'SVM RBF': SVC(kernel='rbf', random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=10000, random_state=42)
}

# Dictionary to store results
results = {'Model': [], 'Accuracy': [], 'Precision': [], 'Recall': []}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results['Model'].append(name)
    results['Accuracy'].append(accuracy_score(y_test, y_pred))
    results['Precision'].append(precision_score(y_test, y_pred))
    results['Recall'].append(recall_score(y_test, y_pred))

# Convert results to dataframe for easy display
results_df = pd.DataFrame(results)
print("\n=== Model Evaluation Results ===")
print(results_df)

# =====================
# PLOT RESULTS
# =====================
metrics = ['Accuracy', 'Precision', 'Recall']
x = np.arange(len(results_df['Model']))  # the label locations
width = 0.2

fig, ax = plt.subplots()
for i, metric in enumerate(metrics):
    ax.bar(x + i*width, results_df[metric], width, label=metric)

ax.set_xlabel('Models')
ax.set_ylabel('Scores')
ax.set_title('Comparison of SVM Kernels and Logistic Regression')
ax.set_xticks(x + width)
ax.set_xticklabels(results_df['Model'], rotation=45, ha='right')
ax.legend()
plt.tight_layout()
plt.show()
