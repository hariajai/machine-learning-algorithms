import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm5
import matplotlib.pyplot as plt

data=pd.read_csv("Popular_Spotify_Songs.csv")
print(data)
x=data.iloc[:,:-1]
print(x)
y=data.iloc[:,-1]
print(y)
