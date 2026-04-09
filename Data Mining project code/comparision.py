import matplotlib.pyplot as plt
import numpy as np

from naiv import values as n
from knn import values as k
from svm1 import values as s
from finaldecisiontree import values as f


# Résultats des différents algorithmes
results = {
    'Naive Bayes': {'Accuracy': n[0], 'Classification Error': n[1], 'Sensitivity': n[2], 'Specificity': n[3]},
    'K-Nearest Neighbors': {'Accuracy': k[0], 'Classification Error': k[1], 'Sensitivity': k[2], 'Specificity': k[3]},
    'Support Vector Machine': {'Accuracy': s[0], 'Classification Error': s[1], 'Sensitivity': s[2], 'Specificity': s[3]},
    'Decision Tree': {'Accuracy': f[0], 'Classification Error': f[1], 'Sensitivity': f[2], 'Specificity': f[3]}
}

# Métriques à visualiser
metrics = ['Accuracy', 'Classification Error', 'Sensitivity', 'Specificity']

# Extraire les valeurs des métriques pour chaque algorithme et métrique
algorithm_names = list(results.keys())
metric_values = {metric: [result[metric] for result in results.values()] for metric in metrics}

# Créer un graphique de barres regroupées
largeur_barre = 0.2
index = np.arange(len(algorithm_names))
fig, ax = plt.subplots(figsize=(12, 8))

for i, metric in enumerate(metrics):
    ax.bar(index + i * largeur_barre, metric_values[metric], largeur_barre, label=metric)

ax.set_xlabel('Algorithmes de Classification')
ax.set_ylabel('Scores')
ax.set_title('Comparing Metrics between Algorithms')
ax.set_xticks(index + largeur_barre * (len(metrics) - 1) / 2)
ax.set_xticklabels(algorithm_names)
ax.legend(loc='best')
plt.ylim(0, 100)  # Définir la limite de l'axe des ordonnées pour correspondre à la plage des valeurs des métriques (0 à 1)
plt.xticks(rotation=15)  # Rotation des étiquettes de l'axe des abscisses pour une meilleure lisibilité
plt.tight_layout()

# Afficher le graphique de barres regroupées
plt.show()
