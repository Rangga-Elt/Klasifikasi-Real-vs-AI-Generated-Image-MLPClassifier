import io
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from google.colab import files
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_auc_score

# Load Data
uploaded = files.upload()
file_name = next(iter(uploaded))
df = pd.read_csv(io.BytesIO(uploaded[file_name]))

# EDA
print("Info Dataset:")
print(df.info())

print("\nJumlah Data Setiap Fitur:")
print(df.count())

print("\nData Kosong Setiap Fitur:")
print(df.isnull().sum())

print("\nData Kosong pada Label 'labels':")
print(df['labels'].isnull().sum())

print("\nJumlah Data Duplikat:")
print(df.duplicated().sum())

print("\nJumlah Kelas pada Label 'labels':")
print(df['labels'].value_counts())

print("\nNilai Korelasi Fitur dengan Label ('labels'):")
print(df.corr()['labels'] * 100)

# Preprocessing
# a. Hapus kolom 'id'
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)
    print("\nKolom 'id' dihapus.")

# b. Hapus duplikat
if df.duplicated().any():
    df.drop_duplicates(inplace=True)
    print("\nData duplikat dihapus.")

# c. Hapus baris dengan label kosong
df.dropna(subset=['labels'], inplace=True)

# d. Pisahkan data uji manual 8000 dari kelas 0 dan 8000 dari kelas 1
class_0 = df[df['labels'] == 0]
class_1 = df[df['labels'] == 1]

test_class_0 = class_0.sample(n=8000, random_state=42)
test_class_1 = class_1.sample(n=8000, random_state=42)

df_test = pd.concat([test_class_0, test_class_1])
df_train = df.drop(df_test.index)

# e. Pisahkan fitur dan label
X_train = df_train.drop('labels', axis=1)
y_train = df_train['labels']
X_test = df_test.drop('labels', axis=1)
y_test = df_test['labels']

# f. Isi NaN dan standarisasi
X_train.fillna(X_train.mean(), inplace=True)
X_test.fillna(X_train.mean(), inplace=True)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Inisialisasi dan latih model
mlp = MLPClassifier(
    hidden_layer_sizes=(200, 100),
    alpha=0.0001,
    batch_size=128,
    learning_rate_init=0.0005,
    max_iter=1000,
    tol=1e-5,
    momentum=0.9,
    learning_rate='adaptive',
    nesterovs_momentum=True,
    activation='relu',
    solver='sgd',
    shuffle=True,
    early_stopping=True,
    n_iter_no_change=20,
    validation_fraction=0.1,
    warm_start=True,
    verbose=False,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)
y_pred = mlp.predict(X_test_scaled)

# Classification Report dan ROC-AUC
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

y_prob = mlp.predict_proba(X_test_scaled)[:, 1]
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Confusion Matrix
# a. Confusion Matrix Bentuk Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# b. Confusion Matrix Bentuk Heatmap
plt.figure(figsize=(4, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix Heatmap')
plt.show()

# Plot Loss Curve
plt.figure(figsize=(5, 4))
plt.plot(mlp.loss_curve_, marker='o')
plt.title('Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# Learning Curve
train_sizes, train_scores, test_scores = learning_curve(mlp, X_train_scaled, y_train, cv=3, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 5), shuffle=True, n_jobs=-1, random_state=42)
train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)
plt.figure(figsize=(8, 4))
plt.plot(train_sizes, train_scores_mean, label='Training Accuracy', marker='o')
plt.plot(train_sizes, test_scores_mean, label='Validation Accuracy', marker='s')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.show()
