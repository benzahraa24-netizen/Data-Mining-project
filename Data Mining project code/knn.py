import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import sklearn.metrics



df = pd.read_csv("datat.csv")

df['sex'] = df['sex'].map({'M': 0, 'F': 1})
df['address'] = df['address'].map({'U': 0, 'R': 1})
df['guardian'] = df['guardian'].map({'mother': 0, 'father': 1})
#df['internet'] = df['internet'].map({'no': 0, 'yes': 1})


predictors = df.values[:, 0:11]
targets = df.values[:,12]

pred_train, pred_test, tar_train, tar_test = train_test_split(predictors, targets, test_size= 0.25)


print(pred_train.shape)
print(pred_test.shape)
print(tar_train.shape)
print(tar_test.shape)

neigh = KNeighborsClassifier(n_neighbors = 1, weights='uniform', algorithm='auto')
neigh.fit(pred_train, tar_train)
y_pred = neigh.predict(pred_test)


#accuracy
a=accuracy_score(tar_test, y_pred, normalize = True)
print("Accuracy is",a*100)

#classification error
c=1- accuracy_score(tar_test, y_pred, normalize = True)
print("Classification error is",c*100)

#sensitivity
se=sklearn.metrics.recall_score(tar_test, y_pred, labels=None, average =  'micro', sample_weight=None)
print("sensitivity is", se*100)

#specificity
sp=1 - sklearn.metrics.recall_score(tar_test, y_pred,labels=None, average =  'micro', sample_weight=None)
print("specificity is", sp*100)

metrics = ['Accuracy', 'Classification Error', 'Sensitivity', 'Specificity']
values = [a*100, c*100, se*100, sp*100]

plt.bar(metrics, values, color=['blue', 'orange', 'green', 'red'])
plt.ylabel('Score')
plt.xlabel('KNN Algorithm')

plt.title('Comparision')
plt.ylim(0, 100)  # Set y-axis limit to match the range of values (0 to 1)
plt.xticks(rotation=15)  # Rotate x-axis labels for better readability
plt.tight_layout()  # Adjust layout for better spacing
plt.show()