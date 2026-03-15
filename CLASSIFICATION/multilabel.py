import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import TfidfVectorizer 
from skmultilearn.adapt import MLkNN 
from sklearn.metrics import hamming_loss, accuracy_score

# Split the data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42) 
print(x_train)
print(x_test)
print(y_train)
print(y_test)

data = pd.read_csv('multilabel.csv') 
X = data["text"] 
y = np.asarray(data[data.columns[1:]]) 

vetorizar = TfidfVectorizer(max_features=3000, max_df=0.85) 
vetorizar.fit(X) 

X_train_tfidf = vetorizar.transform(X_train) 
X_test_tfidf = vetorizar.transform(X_test) 

# using Multi-label kNN classifier 
mlknn_classifier = MLkNN() 
mlknn_classifier.fit(X_train_tfidf, y_train) 

