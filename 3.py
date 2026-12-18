
# Step 1: Import Libraries

import pandas as pd
import numpy as np

from keras.models import Sequential
from keras.layers import Dense

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# Step 2: Create Student Performance Dataset

data = {
    'StudyHours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 4,
                   6, 8, 3, 5, 7, 10, 2, 9, 6, 4],

    'Attendance': [50, 55, 60, 65, 70, 75, 80, 90, 40, 60,
                   75, 85, 55, 70, 80, 95, 45, 90, 85, 65],

    'AssignmentScore': [40, 45, 50, 55, 65, 70, 80, 90, 30, 55,
                        70, 85, 45, 65, 75, 95, 35, 90, 80, 60],

    'PreviousScore': [35, 40, 45, 50, 60, 65, 75, 85, 25, 50,
                      65, 80, 40, 60, 70, 95, 30, 90, 75, 55],

    'SleepHours': [5, 6, 6, 7, 7, 8, 8, 9, 4, 6,
                   7, 8, 5, 7, 8, 9, 5, 8, 7, 6],

    'AboveMedianScore': [0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
                         1, 1, 0, 1, 1, 1, 0, 1, 1, 0]
}

df = pd.DataFrame(data)

print(df.head())


# Step 3: Split Input (X) and Output (Y) Variables

y = df.pop('AboveMedianScore')
x = df

print("Input variables:")
print(x.head())

print("Output variable:")
print(y.head())


# Step 4: Split Dataset into Training and Testing

X_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=0
)


# Step 5: Create Artificial Neural Network Model

model = Sequential()

model.add(Dense(
    10,
    input_dim=5,
    kernel_initializer='normal',
    activation='relu'
))

model.add(Dense(
    6,
    kernel_initializer='normal',
    activation='relu'
))

model.add(Dense(
    1,
    activation='sigmoid'
))


# Step 6: Compile Model

model.compile(
    loss='binary_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)


# Step 7: Train the ANN Model

model_history = model.fit(
    X_train,
    y_train,
    batch_size=4,
    epochs=100,
    validation_split=0.2,
    verbose=1
)


# Step 8: Display Model Summary

model.summary()


# Step 9: Predict Test Set Results

Y_pred = model.predict(X_test)

Y_pred_classes = (Y_pred >= 0.5).astype(int)

print("Actual Values:")
print(y_test.values)

print("Predicted Values:")
print(Y_pred_classes.flatten())


# Step 10: Calculate Model Performance

mae = mean_absolute_error(
    y_test,
    Y_pred_classes.flatten()
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("Mean Absolute Error:", mae)
print("Model Accuracy:", accuracy * 100, "%")


# Step 11: Predict a New Student

new_student = np.array([[7, 85, 80, 75, 8]])

prediction = model.predict(new_student)

if prediction[0][0] >= 0.5:
    print("Student is predicted ABOVE median")
else:
    print("Student is predicted BELOW median")
