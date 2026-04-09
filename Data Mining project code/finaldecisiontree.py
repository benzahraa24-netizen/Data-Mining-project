import time
import graphviz
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz
import sklearn.metrics
from sklearn import tree
from sklearn.metrics import accuracy_score

start_time = time.time()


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

features = list(df.columns[:11])

classifier = DecisionTreeClassifier(criterion = "entropy", random_state = 1, splitter='best')

classifier = classifier.fit(pred_train,tar_train)

predictions = classifier.predict(pred_test)

print(sklearn.metrics.confusion_matrix(tar_test, predictions))

#classification accuracy
print("accuracy of training dataset is{:.2f}".format(classifier.score(pred_train,tar_train)))

print("accuracy of test dataset is {:.2f}".format(classifier.score(pred_test,tar_test)))
#print(accuracy_score(tar_test, predictions, normalize = True))

#error rate
c=1- accuracy_score(tar_test, predictions, normalize = True)
print("Classification error is",c)

#sensitivity

se= sklearn.metrics.recall_score(tar_test, predictions,labels=None, average =  'micro', sample_weight=None)
print("sensitivity is",se)

#specificity
sp= 1 - sklearn.metrics.recall_score(tar_test, predictions,labels=None, average =  'micro', sample_weight=None)
print("specificity is",sp)


#graphe
a=classifier.score(pred_test,tar_test)
metrics = ['Accuracy','Classification Error', 'Sensitivity', 'Specificity']
values = [a*100, c*100, se*100, sp*100]

plt.bar(metrics, values, color=['blue', 'orange', 'green', 'red'])
plt.ylabel('Score')
plt.xlabel('DECISION TREE Algorithm')

plt.title('Comparision')
plt.ylim(0, 100)  # Set y-axis limit to match the range of values (0 to 1)
plt.xticks(rotation=15)  # Rotate x-axis labels for better readability
plt.tight_layout()  # Adjust layout for better spacing
plt.show()

#precision
#print("precision is",sklearn.metrics.precision_score(tar_test, predictions, labels=None, pos_label=1, average =  'micro' ,sample_weight=None))

#Recall



#time to execute
#print("time elapsed: {:.2f}s".format(time.time() - start_time))

# Exporter le graphique de l'arbre de décision au format Graphviz
dot_data = export_graphviz(classifier, out_file=None,
                         feature_names=features,
                         class_names=None,
                         filled=True, rounded=True,
                         special_characters=True)
graph = graphviz.Source(dot_data)

# Sauvegarder le graphique au format PDF
graph_file = "decision_tree"
graph.render(graph_file, format="pdf")

# Afficher le graphique en utilisant le lecteur PDF par défaut (sous macOS)

import platform
if platform.system() == "Darwin":
    import subprocess
    subprocess.run(["open", graph_file + ".pdf"])

# Ou, si vous souhaitez simplement ouvrir le graphique directement dans le navigateur
graph.view()




