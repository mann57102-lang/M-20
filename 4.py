
# 1. Import Necessary Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# 2. Create Dataset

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


# 3. Explore Dataset

print("\nDataset Information:")
df.info()

print("\nStatistical Description:")
print(df.describe())

print("\nDataset Shape:")
print(df.shape)


# 4. Data Preprocessing

# 4.1 Label Encoding

from sklearn.preprocessing import LabelEncoder

lb = LabelEncoder()

df['Department'] = lb.fit_transform(df['Department'])

df['Gender'] = lb.fit_transform(df['Gender'])

df['Overtime'] = lb.fit_transform(df['Overtime'])

print("\nAfter Label Encoding:")
print(df.head())


# 4.2 Feature Selection

# Remove unnecessary columns if present

df = df.drop([], axis=1)

print("\nDataset after Feature Selection:")
print(df.shape)


# 4.3 Train Test Split

y = df.pop('Attrition')

X = df

print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)


# 4.4 Feature Scaling

from sklearn.preprocessing import StandardScaler

sc = StandardScaler()

X_train = sc.fit_transform(X_train)

X_test = sc.transform(X_test)

print("\nScaled Training Data:")
print(X_train)

print("\nScaled Testing Data:")
print(X_test)


# 5. Final Dataset Shapes

print("\nFinal Training Shape:", X_train.shape)
print("Final Testing Shape:", X_test.shape)

print("\nData Preprocessing Completed Successfully!")
