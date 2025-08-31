import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

data = pd.read_csv('payment_fraud.csv')

data = data.drop_duplicates()

data = data.replace([np.inf, -np.inf], np.nan)
data = data.fillna(0)

plt.figure(figsize=(4,4))
sns.countplot(x='label', data=data)
plt.title('Target Distribution')
plt.show()

categorical_features = ['paymentMethod', 'Category']
for col in categorical_features:
    data[col] = data[col].astype(str)
assert 'label' in data.columns, "'label' column missing!"
X = data.drop('label', axis=1)
y = data['label']
assert 'label' not in X.columns, "'label' found in features X!"
numerical_features = ['accountAgeDays', 'numItems', 'localTime', 'paymentMethodAgeDays']
binary_features = ['isWeekend']

plt.figure(figsize=(6,4))
sns.heatmap(data[numerical_features + ['label']].corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features),
        ('bin', 'passthrough', binary_features)]
)
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
]
)

data = data.sample(frac=1, random_state=42).reset_index(drop=True)
X = data.drop('label', axis=1)
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)

print('\nClassification Report:')
print(classification_report(y_test, y_pred))

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X, y, cv=skf, scoring='f1_macro')
print('\nStratifiedKFold F1 macro scores:', scores)
print('Mean F1 macro:', scores.mean())
