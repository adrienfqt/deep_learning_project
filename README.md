# SMS Spam Detection — Machine Learning & Deep Learning

**FOUQUET Adrien**  
*Ingénieur IA / Data — Projet Deep Learning*

---

## 📋 Description du Projet

Ce projet implémente un pipeline complet de détection de spam SMS, depuis l'analyse exploratoire des données jusqu'au déploiement d'un dashboard interactif. Il couvre les approches de Machine Learning classique, de Deep Learning (BiLSTM) et de Deep Learning avancé (Transformer personnalisé).

## 📊 Dataset

**UCI SMS Spam Collection Dataset** — [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

- **5 572 messages SMS** labellisés (ham / spam)
- Répartition : ~87% ham, ~13% spam (déséquilibre de classes)
- Source : messages collectés de sources publiques (UK forum, NUS SMS Corpus)
- **Non versionné dans ce dépôt** (voir `.gitignore`)

### Justification du choix

Ce dataset est idéal pour ce projet car :
1. **Problème de classification binaire NLP** — tâche bien définie et mesurable
2. **Déséquilibre réaliste** — force à traiter le biais/variance et les métriques adaptées (F1, AUC)
3. **Texte bruité** — abréviations, fautes, emojis → nécessite un preprocessing robuste
4. **Benchmark reconnu** — permet de comparer les résultats à la littérature

## 🏗️ Structure du Projet

```
projet_deep/
├── README.md                    # Ce fichier
├── requirements.txt             # Dépendances Python
├── .gitignore                   # Dataset et modèles exclus
├── spam_detection.ipynb         # Notebook principal (tous les jalons)
├── app.py                       # Dashboard Streamlit (Jalon 9)
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py   # Chargement, nettoyage, features (Jalons 1-2)
│   ├── ml_models.py            # Modèles ML classiques (Jalons 3-4)
│   ├── dl_models.py            # BiLSTM / CNN-LSTM (Jalons 5-6)
│   ├── advanced_dl.py          # Transformer personnalisé (Jalon 8)
│   └── evaluation.py           # Métriques et visualisations
└── models/                      # Modèles sauvegardés (non versionné)
    ├── best_ml_model.joblib
    ├── best_lstm.keras
    ├── transformer_model.keras
    └── tokenizer.joblib
```

## 🚀 Installation & Lancement

```bash
# 1. Cloner le dépôt
git clone <url-du-repo>
cd projet_deep

# 2. Créer un environnement virtuel
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Placer le dataset
# Télécharger spam.csv depuis Kaggle et le placer à la racine

# 5. Exécuter le notebook (entraîne et sauvegarde les modèles)
jupyter notebook spam_detection.ipynb

# 6. Lancer le dashboard Streamlit
streamlit run app.py
```

## 📈 Jalons et Architecture

| Jalon | Description | Technologie |
|-------|-------------|-------------|
| 1 – Data | Chargement, inspection, justification | pandas |
| 2 – EDA | Nettoyage, stats, visualisations, wordclouds | matplotlib, seaborn, nltk |
| 3 – ML Classique | TF-IDF + Naive Bayes, LogReg (Ridge/Lasso/ElasticNet), SVM | scikit-learn |
| 4 – Éval ML | Confusion matrix, ROC, courbes d'apprentissage (biais/variance) | scikit-learn |
| 5 – Architecture DL | Bidirectional LSTM avec Embedding | TensorFlow/Keras |
| 6 – Optimisation DL | Adam + gradient clipping, BatchNorm, recherche d'hyperparamètres | TensorFlow/Keras |
| 7 – Comparaison | Tableau comparatif ML vs DL, analyse critique | pandas |
| 8 – DL Avancé | Transformer personnalisé (Multi-Head Attention + Positional Encoding) | TensorFlow/Keras |
| 9 – Déploiement | Dashboard interactif avec analyse de message | Streamlit |

## 🔬 Résultats (test set — 1034 exemples)

| Modèle | F1-Score | AUC-ROC | Seuil | Type |
|--------|----------|---------|-------|------|
| Logistic Regression (L2) tuned | **0.9016** | 0.9923 | 0.50 | ML |
| BiLSTM (Bidirectionnel) | **0.9147** | 0.9915 | 0.30 | DL |
| Transformer (from scratch) | **0.9027** | 0.9833 | 0.97 | DL Avancé |

> Les seuils de classification ont été optimisés sur le jeu de validation (F1 maximum).
> L'AUC élevée sur tous les modèles montre une excellente discrimination ham/spam.

## 🤖 Transparence IA

Ce projet a été développé avec l'assistance de **Claude (Anthropic)** pour :
- La génération du squelette de code et des modules Python
- La structuration du notebook Jupyter
- La rédaction du README et des commentaires

**Limites rencontrées :**
- Les modèles Transformer nécessitent un GPU pour un entraînement rapide
- Le dataset est relativement petit (5 572 exemples), limitant la démonstration du Transfer Learning
- La recherche exhaustive d'hyperparamètres est coûteuse en temps sur CPU

**Vérification humaine :**
- Toute la logique ML/DL a été vérifiée et validée
- Les résultats ont été interprétés et analysés manuellement
- Les choix d'architecture sont justifiés dans le notebook

## 📝 Labels Git

| Label | Contenu |
|-------|---------|
| `data` | Chargement et inspection du dataset |
| `eda` | Analyse exploratoire et nettoyage |
| `ml` | Implémentation ML classique |
| `eval-ml` | Évaluation des modèles ML |
| `dl` | Architecture Deep Learning |
| `opti-dl` | Optimisation et hyperparamètres |
| `eval-dl` | Évaluation et comparaison DL |

---

*FOUQUET Adrien — 2026*
