import numpy as np
import pandas as pd
data=pd.read_csv("Year_and_month.csv")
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

import matplotlib.pyplot as plt
plt.scatter(x_test,y_test,color="Violet")
plt.plot(x_train,model.predict(x_train),color="green")
plt.title("No correlation")
plt.xlabel("year")
plt.ylabel("month")
plt.show()
                    
