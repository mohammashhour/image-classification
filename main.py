import os
from skimage.io import imread
from skimage.transform import resize
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

DATA_PATH = "C:/Users/moham/OneDrive/Desktop/image classification feature extraction"
categories = ["empty",'not_empty']

data = []
labels = []

for category_idx,category in enumerate(categories):
    for file in os.listdir(os.path.join(DATA_PATH,category)):
        image_path = os.path.join(DATA_PATH,category,file)
        image = imread(image_path)
        image = resize(image,(15,15))
        data.append(image.flatten())
        labels.append(category_idx)

data = np.asarray(data)
labels = np.asarray(labels)

xtrain, xtest , ytrain, ytest = train_test_split(data,labels,test_size=0.2,stratify=labels,shuffle=True)

classifier = SVC()

parameters =[{'gamma':[0.01,0.001,0.0001],"C":[1,10,100,1000]}]

grid_search = GridSearchCV(classifier,parameters)

grid_search.fit(xtrain,ytrain)

best_estimator  = grid_search.best_estimator_

ypred = best_estimator.predict(xtest)

score = accuracy_score(ypred,ytest)

print("{}% of samples that were correct".format(str(score*100)))

pickle.dump(best_estimator,open("./classifiermodel.p",'wb'))