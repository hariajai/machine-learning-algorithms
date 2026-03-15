import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm5
import matplotlib.pyplot as plt
data=pd.read_csv("House_Price_India.csv")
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

bedrooms = int(input('enter the number of bedrooms : '))
bathrooms= int(input("Enter the bathrooms: "))
living_area = int(input('enter the living area: '))
floors = int(input('enter the number of floors: '))
lot_area = int(input('enter the lot area: '))
area_basement = int(input('enter the area of basement : '))
area_house = int(input('enter the area of house: '))
views = int(input('enter the number of views: '))

new_data=model.predict([[bedrooms,bathrooms,living_area,floors,lot_area,area_basement,area_house,views]])
print(new_data)

residuals = y_test - y_predict
sns.residplot(x=residuals,y=y_predict, lowess=True, scatter_kws={'alpha': 0.5}, line_kws={'color': 'red', 'lw': 1, 'alpha': 0.8})
plt.xlabel('Predicted values')
plt.ylabel('Residuals')
plt.title('Residuals vs Predicted values')
plt.show()

