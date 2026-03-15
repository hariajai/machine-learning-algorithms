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

area = int(input('enter the area: '))
bedrooms= int(input("Enter the bedrooms: "))
bathrooms = int(input('enter the bathrooms: '))
stories = int(input('enter the stories: '))
guestroom = int(input('enter the guestroom: '))
hotwaterheating = int(input('enter the hotwaterheating: '))
airconditioning= int(input('enter the airconditioning: '))
parking = int(input('enter the parking: '))

new_data=np.array([[area,bedrooms,bathrooms,stories,guestroom,hotwaterheating,airconditioning,parking]])
print(new_data)

new_predict=model.predict(new_data)
print(new_predict)

