import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm5
import matplotlib.pyplot as plt

data=pd.read_csv("Popular_songs.csv")
print(data)
x=data.iloc[:,:-1]
print(x)
y=data.iloc[:,-1]
print(y)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=0)
print(x_train)
print(x_test)
print(y_train)
print(y_test)

from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train,y_train)
y_predict=model.predict(x_test)
print(y_predict)

artist_count = int(input('enter the number of bedrooms : '))
released_year= int(input("Enter the bathrooms: "))
released_month = int(input('enter the living area: '))
released_day= int(input('enter the number of floors: '))
spotify_playlists = int(input('enter the lot area: '))
spotify_charts = int(input('enter the area of basement : '))
bpm = int(input('enter the area of house: '))
liveness = int(input('enter the number of views: '))

new_data=model.predict([[artist_count,released_year,released_month,released_day,spotify_playlists,spotify_charts,bpm,liveness]])
print(new_data)

residuals= y_test-y_predict
sns.residplot(x=residuals,y=y_test,lowess=True,scatter_kws={'alpha':0.5},line_kws={'color':'blue','lw':1,'alpha':0.8})
plt.xlabel="predicted values"
plt.ylabel="residuals"
plt.title="residuals vs predicted values"
plt.show()
