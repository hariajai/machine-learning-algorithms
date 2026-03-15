import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay,classification_report,accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


data = pd.read_csv("mobile_pricedata.csv")
x = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
print(x_train)
print(x_test)
print(y_train)
print(y_test)


model=RandomForestClassifier(n_estimators=10, max_features=2, max_leaf_nodes=5,random_state=42)
model.fit(x_train, y_train)
print(model)


y_predict = model.predict(x_test)
print(y_predict)




print(classification_report(y_test, y_predict))

print("Accuracy Score:", accuracy_score(y_test, y_predict))

battery_power = int(input('Enter the battery_power: '))
dual_sim = int(input('Enter the dual_sim: '))
mobile_wt = int(input('Enter the mobile_wt: '))
n_cores = int(input('Enter the n_cores: '))
px_height = float(input('Enter the px_height: '))
px_width = float(input('Enter the px_width: '))
touch_screen = int(input('Enter the touch_screen: '))
wifi = int(input('Enter the wifi: '))
    
new_data = model.predict([[battery_power, dual_sim, mobile_wt, n_cores, px_height, px_width,touch_screen, wifi]])
print(new_data)
    
if np.round(new_data) == 0:
    print("Low cost")
elif np.round(new_data) == 1:
    print("Medium cost")
elif np.round(new_data) == 1:
    print("High cost")
else:
    print("Very High cost")

conf_matrix = confusion_matrix(y_test, y_predict)
cmdisplay = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=model.classes_)
cmdisplay.plot()
plt.show()


