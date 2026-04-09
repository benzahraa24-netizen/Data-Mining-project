# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import numpy as np

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import sklearn.metrics


datas= pd.read_csv("datat.csv")


datas['sex'] = datas['sex'].map({'M': 0, 'F': 1})
datas['address'] = datas['address'].map({'U': 0, 'R': 1})
datas['guardian'] = datas['guardian'].map({'mother': 0, 'father': 1})


predictors = datas.values[:, 0:11]
targets = datas.values[:,12]


pred_train, pred_test, targ_train, targ_test = train_test_split(predictors, targets, test_size=0.33)

clf =svm.SVC(kernel='rbf', C=1000, gamma=1000)
clf.fit(pred_train,targ_train)

pred = clf.predict(pred_test)

#accuracy
a=accuracy_score(targ_test, pred, normalize = True)
print("Accuracy is",a*100)

#classification error
c=1- accuracy_score(targ_test, pred, normalize = True)
print("Classification error is",c*100)

#sensitivity
se=sklearn.metrics.recall_score(targ_test, pred, labels=None, average =  'micro', sample_weight=None)
print("sensitivity is", se*100)

#specificity
sp=1 - sklearn.metrics.recall_score(targ_test, pred,labels=None, average =  'micro', sample_weight=None)
print("specificity is", sp*100)

metrics = ['Accuracy', 'Classification Error', 'Sensitivity', 'Specificity']
values = [a*100, c*100, se*100, sp*100]

plt.bar(metrics, values, color=['blue', 'orange', 'green', 'red'])
plt.ylabel('Score')
plt.xlabel('SVM Algorithm')


plt.title('Comparision')
plt.ylim(0, 100)  # Set y-axis limit to match the range of values (0 to 1)
plt.xticks(rotation=15)  # Rotate x-axis labels for better readability

plt.tight_layout()  # Adjust layout for better spacing
plt.show()