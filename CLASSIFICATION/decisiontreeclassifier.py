import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load and prepare the data
data = pd.read_csv("Diabetes_data.csv")
x = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# Split the data into training and test sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
print(x_train)
print(x_test)
print(y_train)
print(y_test)

# Train the decision tree classifier
clf = DecisionTreeClassifier()
clf.fit(x_train, y_train)
print(clf)
# Predict on the test set
y_predict = clf.predict(x_test)
print(y_predict)


Pregnancies = int(input('Enter the Pregnancies: '))
Glucose = int(input('Enter the Glucose: '))
BloodPressure = int(input('Enter the BloodPressure: '))
SkinThickness = int(input('Enter the SkinThickness: '))
Insulin = int(input('Enter the Insulin: '))
BMI = float(input('Enter the BMI: '))
DiabetesPedigreeFunction = float(input('Enter the DiabetesPedigreeFunction: '))
Age = int(input('Enter the Age: '))
    
new_data = clf.predict([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]])
print(new_data)
    
if np.round(new_data) == 0:
    print("No Diabetes")
else:
    print("Diabetes")


# Display the confusion matrix for the test set
conf_matrix = confusion_matrix(y_test, y_predict)
cmdisplay = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=[0, 1])
cmdisplay.plot()
plt.show()
