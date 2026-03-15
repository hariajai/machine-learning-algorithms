import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings("ignore")
import seaborn as sns
import matplotlib.pyplot as plt

# Load the data
data = pd.read_csv('Loan_data.csv')
print(data.head(5))

# Separate features and target
x = data.iloc[:, :-1]
y = data.iloc[:, -1]
print(x.head(5))
print(y.head(5))

# Normalize numerical features
mmax = MinMaxScaler()
x[['age', 'income', 'credit_score']] = mmax.fit_transform(x[['age', 'income', 'credit_score']])
print(x.head(5))

# Check unique values of categorical features
print(x['gender'].unique())
print(x['occupation'].unique())
print(x['education_level'].unique())
print(x['marital_status'].unique())

# Encode categorical features
x['gender'].replace(['Male', 'Female'], [0, 1], inplace=True)
x['occupation'].replace(['Engineer', 'Analyst', 'Photographer', 'Student'], [10, 20, 30, 40], inplace=True)
x['education_level'].replace(["Bachelor's", "Master's", 'High School', "Associate's"], [0, 1, 2, 3], inplace=True)
x['marital_status'].replace(['Single', 'Married'], [0, 1], inplace=True)
print(x.head(5))

# Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=0)
print(x_train.head(5))
print(x_test.head(5))
print(y_train.head(5))
print(y_test.head(5))

# Train the logistic regression model
model = LogisticRegression()
model.fit(x_train, y_train)

# Make predictions
y_predict_proba = model.predict_proba(x_test)[:, 1]

# Select a feature to plot against
x_feature = 'age'  # You can choose 'income' or 'credit_score' as well

# Plot logistic regression curve
plt.figure(figsize=(10, 6))
sns.regplot(x=x_test[x_feature], y=y_predict_proba, logistic=True, ci=None, scatter_kws={'color': 'black'}, line_kws={'color': 'red'})

plt.xlabel('x_feature')
plt.ylabel('Probability')
plt.title('Logistic Regression Curve')
plt.show()




