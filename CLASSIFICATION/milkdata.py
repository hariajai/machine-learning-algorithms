import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("milknew.csv")
x=data.iloc[:,:-1].values
y=data.iloc[:,-1].values
print(x)
print(y)

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.25,random_state=0)
print(x_train)
print(x_test)
print(y_train)
print(y_test)


from sklearn.ensemble import RandomForestRegressor
model=RandomForestRegressor(n_estimators=10, max_features=2, max_leaf_nodes=5,random_state=42)
model.fit(x_train, y_train)
print(model)
