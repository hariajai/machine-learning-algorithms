import numpy as np
import pandas as pd
data=pd.read_csv("Heart_disease_data.csv")
print(data)
x=data.iloc[:,:-1].values
print(x)
y=data.iloc[:,-1].values
print(y)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=0)
print(x_train)
print(x_test)
print(y_train)
print(x_test)

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train,y_train)
y_predict=model.predict(x_test)
print(y_predict)

age = int(input('enter the patient age: '))
sex= int(input("Enter the sex: "))
cp = int(input('enter the cp: '))
trestbps = int(input('enter the trestbps: '))
chol = int(input('enter the chol: '))
fbs = int(input('enter the fbs: '))
restecg = int(input('enter the restecg: '))
thalach = int(input('enter the thalach: '))

new_data=model.predict([[age,sex,cp,trestbps,chol,fbs,restecg,thalach]])
print(new_data)

if np.round(new_data)  == 0:
    print("No heart disease")
else:
    print("Heart disease")

import sklearn.metrics as sm
print("Mean absolute error =", round(sm.mean_absolute_error(y_test, y_predict), 2)) 
print("Mean squared error =", round(sm.mean_squared_error(y_test, y_predict), 2)) 
print("Median absolute error =", round(sm.median_absolute_error(y_test, y_predict), 2)) 
print("Explain variance score =", round(sm.explained_variance_score(y_test, y_predict), 2)) 
print("R2 score =", round(sm.r2_score(y_test, y_predict), 2))
