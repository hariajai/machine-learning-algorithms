# -*- coding: utf-8 -*-
# MLP for Pima Indians Dataset Serialize to JSON and HDF5
import numpy as np
from keras.preprocessing import image
from keras.models import Sequential
from keras.layers import Dense
from keras.models import model_from_json
import os
import cv2

json_file = open('model.json', 'r')
loaded_model_json = json_file.read()
json_file.close()
loaded_model = model_from_json(loaded_model_json)
# load weights into new model
loaded_model.load_weights("model.h5")
print("Loaded model from disk")

#label=['aneurysms','hemorrhages','normal']

def classify(img_file):
    img_name = img_file
    test_image = image.load_img(img_name, target_size = (128,128))

    test_image = image.img_to_array(test_image)
    test_image = np.expand_dims(test_image, axis=0)
    result = loaded_model.predict(test_image)
    a=np.round(result[0][0])
    b=np.round(result[0][1])
    
    

    print(a)
    print(b)
    
    
    if a == 1:
        prediction = 'BENIGN'
        print(prediction)
    elif b == 1:
        prediction = 'MALIGNANT'
        print(prediction)
    

import os
path = 'data/test'
files = []
# r=root, d=directories, f = files
for r, d, f in os.walk(path):
   for file in f:
     if '.jpg' in file:
       files.append(os.path.join(r, file))

for f in files:
   classify(f)
   print('\n')





