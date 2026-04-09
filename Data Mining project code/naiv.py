
import pandas as pd
import sklearn.metrics

import matplotlib.pyplot as plt

import numpy as np
# For preprocessing the data
from sklearn.impute import SimpleImputer
from sklearn import preprocessing
# To split the dataset into train and test datasets
from sklearn.model_selection import train_test_split
# To model the Gaussian Navie Bayes classifier
from sklearn.naive_bayes import GaussianNB
# To calculate the accuracy score of the

from sklearn.metrics import accuracy_score



adult_df_rev = pd.read_csv("datat.csv")
# Assuming adult_df_rev is your DataFrame
new_column_order = ['sex','age','Medu','Fedu','studytime','failures','famrel','freetime','health','absences','address','guardian','G3']
adult_df_rev = adult_df_rev[new_column_order]

#print(adult_df.isnull().sum())

'''for value in ['sex' ]:
    print (value,":", sum(adult_df[value] == '?'))'''

adult_df_rev = adult_df_rev

le = preprocessing.LabelEncoder()
sex_cat = le.fit_transform(adult_df_rev.sex)
address_cat = le.fit_transform(adult_df_rev.address)
guardian_cat   = le.fit_transform(adult_df_rev.guardian)

adult_df_rev['sex_cat'] = sex_cat
adult_df_rev['address_cat'] = address_cat
adult_df_rev['guardian_cat'] = guardian_cat

dummy_fields = ['sex','address','guardian']
adult_df_rev = adult_df_rev.drop(dummy_fields, axis = 1)
print(adult_df_rev.head())

# Assuming adult_df_rev is your DataFrame
new_column_order = ['sex_cat','age','Medu','Fedu','studytime','failures','famrel','freetime','health','absences','address_cat','guardian_cat','G3']
adult_df_rev = adult_df_rev.reindex(columns=new_column_order)

print(adult_df_rev)

'''num_features = ['sex_cat','age','Medu','Fedu','studytime','failures','famrel','freetime','health','absences','address_cat','guardian_cat','G3']

scaled_features = {}
for each in num_features:
    mean, std = adult_df_rev[each].mean(), adult_df_rev[each].std()
    scaled_features[each] = [mean, std]
    adult_df_rev.loc[:, each] = (adult_df_rev[each] - mean) / std '''

print(adult_df_rev)
features = adult_df_rev.values[:, :11]
target = adult_df_rev.values[:, 11]
features_train, features_test, target_train, target_test = train_test_split(features, target, test_size=0.3, random_state=10)

clf = GaussianNB()
clf.fit(features_train, target_train)
target_pred = clf.predict(features_test)
print(target_pred)


#accuracy
a=accuracy_score(target_test, target_pred, normalize = True)
print("Accuracy is",a*100)

#classification error
c=1- accuracy_score(target_test, target_pred, normalize = True)
print("Classification error is",c*100)

#sensitivity
se=sklearn.metrics.recall_score(target_test, target_pred, labels=None, average =  'micro', sample_weight=None)
print("sensitivity is", se*100)

#specificity
sp=1 - sklearn.metrics.recall_score(target_test, target_pred,labels=None, average =  'micro', sample_weight=None)
print("specificity is", sp*100)
def addition(a, c,se,sp):
    """Cette fonction calcule la somme de deux nombres."""
    values = [a * 100, c * 100, se * 100, sp * 100]

    return values

metrics = ['Accuracy', 'Classification Error', 'Sensitivity', 'Specificity']
values = [a*100, c*100, se*100, sp*100]

plt.bar(metrics, values, color=['blue', 'orange', 'green', 'red'])
plt.ylabel('Score')
plt.xlabel('NAIV Algorithm')

plt.title('Comparision')
plt.ylim(0, 100)  # Set y-axis limit to match the range of values (0 to 1)
plt.xticks(rotation=15)  # Rotate x-axis labels for better readability
plt.tight_layout()  # Adjust layout for better spacing
plt.show()