
# =====================================================
# 1. IMPORT NECESSARY LIBRARIES
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

import keras
from keras.models import Sequential
from keras.layers import Dense, Dropout


# =====================================================
# 2. CREATE EMPLOYEE ATTRITION DATASET
# =====================================================

data = {
    'Age': [25, 30, 35, 40, 28, 45, 32, 50, 29, 38,
            26, 42, 33, 48, 31, 37, 27, 44, 36, 41],

    'Department': ['IT', 'HR', 'Sales', 'IT', 'HR',
                   'Sales', 'IT', 'HR', 'Sales', 'IT',
                   'HR', 'Sales', 'IT', 'HR', 'Sales',
                   'IT', 'HR', 'Sales', 'IT', 'HR'],

    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male',
               'Female', 'Male', 'Male', 'Female', 'Male',
               'Female', 'Male', 'Female', 'Male', 'Female',
               'Male', 'Female', 'Male', 'Female', 'Male'],

    'MonthlyIncome': [25000, 30000, 45000, 60000, 28000,
                      70000, 40000, 80000, 32000, 55000,
                      26000, 75000, 42000, 85000, 38000,
                      58000, 29000, 72000, 50000, 68000],

    'Experience': [1, 3, 5, 10, 2, 15, 6, 20, 2, 8,
                   1, 16, 7, 22, 4, 9, 2, 18, 8, 12],

    'JobSatisfaction': [2, 4, 3, 5, 2, 4, 3, 5, 1, 4,
                        2, 5, 3, 4, 2, 5, 1, 4, 3, 5],

    'Overtime': ['Yes', 'No', 'Yes', 'No', 'Yes',
                 'No', 'Yes', 'No', 'Yes', 'No',
                 'Yes', 'No', 'Yes', 'No', 'Yes',
                 'No', 'Yes', 'No', 'Yes', 'No'],

    'Attrition': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                  1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

print(df.head())
print(df.info())
print(df.describe())


# =====================================================
# 3. DATA PREPROCESSING
# =====================================================

# 3.1 Label Encoding

lb = LabelEncoder()

df['Department'] = lb.fit_transform(df['Department'])
df['Gender'] = lb.fit_transform(df['Gender'])
df['Overtime'] = lb.fit_transform(df['Overtime'])


# 3.2 Feature Selection

y = df.pop('Attrition')
X = df


# 3.3 Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0,
    stratify=y
)


# 3.4 Feature Scaling

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# =====================================================
# 4. MODEL BUILDING
# =====================================================

# Initialize the ANN

classifier = Sequential()


# Add Input Layer and First Hidden Layer

classifier.add(Dense(
    units=6,
    kernel_initializer='he_uniform',
    activation='relu',
    input_dim=7
))


# Add Second Hidden Layer

classifier.add(Dense(
    units=6,
    kernel_initializer='he_uniform',
    activation='relu'
))


# Add Output Layer

classifier.add(Dense(
    units=1,
    kernel_initializer='glorot_uniform',
    activation='sigmoid'
))


# Compile ANN

classifier.compile(
    optimizer='Adamax',
    loss='binary_crossentropy',
    metrics=['accuracy']
)


# Train ANN

model_history = classifier.fit(
    X_train,
    y_train,
    batch_size=4,
    epochs=100,
    validation_split=0.2,
    verbose=1
)


# Display Model Summary

classifier.summary()


# =====================================================
# 5. MODEL EVALUATION
# =====================================================

# Predict Test Set Results

Y_pred = classifier.predict(X_test)

print("Predicted Probabilities:")
print(Y_pred)


# Convert Probabilities into 0 or 1

Y_pred = (Y_pred > 0.5).astype(int)

print("Predicted Classes:")
print(Y_pred.flatten())


# Confusion Matrix

cm = confusion_matrix(y_test, Y_pred)

print("Confusion Matrix:")
print(cm)


# Plot Confusion Matrix

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Employee Attrition Confusion Matrix')
plt.show()


# Calculate Accuracy

score = accuracy_score(y_test, Y_pred)

print("Model Accuracy:", score * 100, "%")


# =====================================================
# 6. PLOT TRAINING ACCURACY AND LOSS
# =====================================================

plt.figure(figsize=(10, 4))

plt.plot(model_history.history['accuracy'], label='Training Accuracy')
plt.plot(model_history.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('ANN Training Accuracy')

plt.legend()
plt.show()


plt.figure(figsize=(10, 4))

plt.plot(model_history.history['loss'], label='Training Loss')
plt.plot(model_history.history['val_loss'], label='Validation Loss')

plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('ANN Training Loss')

plt.legend()
plt.show()
