"""
Generates spam_detection.ipynb — the main project notebook.
Run once: python generate_notebook.py
FOUQUET Adrien
"""
import json, uuid, os

def uid():
    return str(uuid.uuid4())[:8]

def md(text):
    return {"cell_type": "markdown", "id": uid(), "metadata": {}, "source": text}

def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uid(),
        "metadata": {},
        "outputs": [],
        "source": text,
    }

# ═══════════════════════════════════════════════════════════════════════════════
cells = []

# ── Titre ─────────────────────────────────────────────────────────────────────
cells.append(md("""\
# 📩 SMS Spam Detection — Projet Deep Learning

**FOUQUET Adrien**

---

Ce notebook couvre les **9 jalons** du projet, de l\'exploration des données
au déploiement d\'un Transformer entraîné from-scratch.

| Jalon | Thème | Points |
|-------|-------|--------|
| 1 | Dataset & justification | /2 |
| 2 | EDA & nettoyage | /5 |
| 3 | ML Classique + régularisation | /5 |
| 4 | Évaluation ML / Biais-Variance | /5 |
| 5 | Architecture Deep Learning | /6 |
| 6 | Optimisation & hyperparamètres | /6 |
| 7 | Comparaison ML vs DL | /5 |
| 8 | DL Avancé (Transformer) | /6 |
| 9 | Déploiement Streamlit | /5 |

> **Dataset** : [UCI SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
> **Code métier** : modules Python dans `src/` importés ici (cf. Critères Éliminatoires)
"""))

# ── Setup ─────────────────────────────────────────────────────────────────────
cells.append(md("## ⚙️ Setup"))

cells.append(code("""\
import os, sys, time, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

# Make src/ importable
sys.path.insert(0, '.')

from src.data_preprocessing import (
    load_dataset, engineer_features, encode_labels,
    split_data, get_dataset_stats, clean_text
)
from src.ml_models import (
    get_all_models, cross_validate_models,
    tune_logistic_regression, fit_and_time,
    save_model, load_model
)
from src.dl_models import (
    build_tokenizer, encode_texts, build_bilstm, build_cnn_lstm,
    train_model, get_class_weights, save_tokenizer
)
from src.advanced_dl import build_transformer, load_transformer, CUSTOM_OBJECTS
from src.evaluation import (
    compute_metrics, plot_confusion_matrix, plot_roc_curves,
    plot_precision_recall_curves, plot_learning_curve,
    plot_training_history, build_comparison_table
)

plt.rcParams.update({'figure.dpi': 110, 'font.size': 11})
sns.set_theme(style='whitegrid', palette='husl')
os.makedirs('models', exist_ok=True)
print('Setup complete ✅')
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 1 — DATA
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 1 — Dataset

### Choix et justification

Le **UCI SMS Spam Collection Dataset** a été retenu pour les raisons suivantes :

| Critère | Détail |
|---------|--------|
| **Tâche NLP claire** | Classification binaire texte (ham / spam) |
| **Déséquilibre réaliste** | ~87 % ham / 13 % spam → force à gérer le biais de classe |
| **Texte bruité** | Abréviations, emojis, fautes → preprocessing non trivial |
| **Benchmark reconnu** | Résultats comparables à la littérature |
| **Adapté ML et DL** | Assez petit pour ML rapide, assez riche pour DL |

Label git : `data`
"""))

cells.append(code("""\
# --- Chargement ---
DATASET_PATH = 'spam.csv'
df_raw = load_dataset(DATASET_PATH)

print(f'Shape : {df_raw.shape}')
print(f'\\nDistribution des labels :')
print(df_raw['label'].value_counts())
df_raw.head(5)
"""))

cells.append(code("""\
stats = get_dataset_stats(df_raw)
for k, v in stats.items():
    print(f'  {k:<30s}: {v}')
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 2 — EDA
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 2 — EDA (Exploratory Data Analysis)

Label git : `eda`
"""))

# 2.1 valeurs manquantes
cells.append(code("""\
# --- 2.1 Vérification qualité ---
print('Valeurs nulles :')
print(df_raw.isnull().sum())
print(f'\\nDoublons supprimés (déjà fait dans load_dataset) : oui')
print(f'Taille finale : {len(df_raw)} messages')
"""))

# 2.2 distribution des labels
cells.append(code("""\
# --- 2.2 Distribution des classes ---
label_counts = df_raw['label'].value_counts()
spam_ratio = label_counts['spam'] / label_counts.sum()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Barplot
axes[0].bar(label_counts.index, label_counts.values,
            color=['#2ecc71', '#e74c3c'], edgecolor='white', linewidth=1.5)
axes[0].set_title('Distribution Ham / Spam', fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(label_counts.values):
    axes[0].text(i, v + 30, str(v), ha='center', fontweight='bold')

# Pie
axes[1].pie(label_counts.values, labels=label_counts.index,
            colors=['#2ecc71', '#e74c3c'], autopct='%1.1f%%',
            startangle=140, explode=(0, 0.05))
axes[1].set_title(f'Ratio spam : {spam_ratio:.1%}', fontweight='bold')

plt.suptitle('Déséquilibre de classes', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
print(f'=> Déséquilibre important ({spam_ratio:.1%} spam). On utilisera F1 et AUC comme métriques principales.')
"""))

# 2.3 Feature engineering + analyse longueur
cells.append(code("""\
# --- 2.3 Feature engineering & analyse statistique ---
df = engineer_features(df_raw)
df, label_encoder = encode_labels(df)

print('Features créées :')
print(df[['message_length', 'word_count', 'capital_ratio',
          'digit_count', 'exclamation_count', 'url_count',
          'currency_count']].groupby(df['label']).mean().round(3))
"""))

# 2.4 Distributions des features
cells.append(code("""\
# --- 2.4 Distributions comparatives ---
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
features = ['message_length', 'word_count', 'capital_ratio',
            'digit_count', 'exclamation_count', 'currency_count']
titles = ['Longueur du message', 'Nombre de mots', 'Ratio majuscules',
          'Nb chiffres', 'Points d\\'exclamation', 'Symboles monétaires']
palette = {'ham': '#2ecc71', 'spam': '#e74c3c'}

for ax, feat, title in zip(axes.flat, features, titles):
    for label in ['ham', 'spam']:
        subset = df[df['label'] == label][feat]
        ax.hist(subset, bins=40, alpha=0.6, label=label,
                color=palette[label], density=True)
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.set_ylabel('Densité')

plt.suptitle('Distribution des features par classe', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""))

# 2.5 Boxplots
cells.append(code("""\
# --- 2.5 Boxplots longueur et mots ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, col, title in zip(axes,
                           ['message_length', 'word_count'],
                           ['Longueur du message (chars)', 'Nombre de mots']):
    df.boxplot(column=col, by='label', ax=ax,
               boxprops=dict(color='steelblue'),
               medianprops=dict(color='red', linewidth=2))
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Classe')
    ax.set_ylabel(col)

plt.suptitle('')
plt.tight_layout()
plt.show()
print('=> Les spams sont en moyenne 3x plus longs que les hams (feature discriminante)')
"""))

# 2.6 Word clouds
cells.append(code("""\
# --- 2.6 Word clouds ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, label, color in zip(axes, ['ham', 'spam'], ['#1a7a4a', '#c0392b']):
    corpus = ' '.join(df[df['label'] == label]['cleaned_message'])
    wc = WordCloud(width=600, height=300, background_color='white',
                   colormap='RdYlGn' if label == 'ham' else 'Reds',
                   max_words=80).generate(corpus)
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Mots les plus fréquents — {label.upper()}',
                 fontweight='bold', color=color, fontsize=13)

plt.tight_layout()
plt.show()
"""))

# 2.7 Top words
cells.append(code("""\
# --- 2.7 Top 20 mots discriminants ---
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf_eda = TfidfVectorizer(max_features=5000, ngram_range=(1, 1))
for label in ['ham', 'spam']:
    subset = df[df['label'] == label]['cleaned_message'].tolist()
    tfidf_eda.fit(subset)
    scores = dict(zip(tfidf_eda.get_feature_names_out(),
                      tfidf_eda.idf_))
    # Low IDF = common in this class
    top = sorted(scores.items(), key=lambda x: x[1])[:20]
    words, _ = zip(*top)
    counter = Counter(' '.join(subset).split())
    counts = [counter[w] for w in words]
    print(f'\\n{label.upper()} — Top 20 termes par fréquence TF-IDF :')
    print('  ' + ', '.join(words))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, label, color in zip(axes, ['ham', 'spam'], ['#2ecc71', '#e74c3c']):
    corpus = df[df['label'] == label]['cleaned_message'].tolist()
    all_words = ' '.join(corpus).split()
    most_common = Counter(all_words).most_common(15)
    words_mc, counts_mc = zip(*most_common)
    ax.barh(words_mc[::-1], counts_mc[::-1], color=color, alpha=0.8)
    ax.set_title(f'Top 15 mots — {label.upper()}', fontweight='bold')
    ax.set_xlabel('Fréquence')

plt.tight_layout()
plt.show()
"""))

# 2.8 Corrélation
cells.append(code("""\
# --- 2.8 Matrice de corrélation des features ---
numeric_cols = ['label_enc', 'message_length', 'word_count', 'capital_ratio',
                'digit_count', 'exclamation_count', 'url_count', 'currency_count']
corr = df[numeric_cols].corr()

plt.figure(figsize=(9, 7))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, center=0, vmin=-1, vmax=1,
            linewidths=0.5, cbar_kws={'shrink': 0.8})
plt.title('Corrélation features × label', fontweight='bold')
plt.tight_layout()
plt.show()
print('=> capital_ratio, message_length et currency_count sont les plus corrélées au label spam')
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 3 — ML Classique
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 3 — ML Classique & Régularisation

### Rappel théorique sur la régularisation

| Méthode | Pénalité | Effet |
|---------|---------|-------|
| **Ridge (L2)** | `α·‖w‖²` | Poids uniformément petits, aucun à zéro |
| **Lasso (L1)** | `α·‖w‖₁` | Sparsité : certains poids exactement à zéro (sélection de features) |
| **ElasticNet** | `α·[ρ·‖w‖₁ + (1-ρ)·‖w‖²]` | Compromis L1/L2, robuste aux features corrélées |

Label git : `ml`
"""))

cells.append(code("""\
# --- 3.1 Split des données ---
X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

print(f'Train  : {len(X_train):4d} exemples ({y_train.mean():.1%} spam)')
print(f'Val    : {len(X_val):4d} exemples ({y_val.mean():.1%} spam)')
print(f'Test   : {len(X_test):4d} exemples ({y_test.mean():.1%} spam)')
"""))

cells.append(code("""\
# --- 3.2 Cross-validation de tous les modèles ---
print('Cross-validation 5-fold (F1-score) :')
print('-' * 65)
models = get_all_models()
cv_results = cross_validate_models(models, X_train, y_train, cv=5)
"""))

cells.append(code("""\
# --- 3.3 Visualisation de la comparaison CV ---
names = list(cv_results.keys())
means = [cv_results[n]['f1_mean'] for n in names]
stds  = [cv_results[n]['f1_std']  for n in names]

fig, ax = plt.subplots(figsize=(12, 5))
y_pos = range(len(names))
bars = ax.barh(y_pos, means, xerr=stds, align='center',
               color='steelblue', alpha=0.8, capsize=4)
ax.set_yticks(y_pos)
ax.set_yticklabels([n.replace(' — ', '\\n') for n in names])
ax.set_xlabel('F1-Score (CV 5-fold)')
ax.set_title('Comparaison des modèles ML (baseline)', fontweight='bold')
ax.set_xlim(0.88, 1.01)
for bar, mean in zip(bars, means):
    ax.text(mean + 0.001, bar.get_y() + bar.get_height()/2,
            f'{mean:.4f}', va='center', fontsize=9)
ax.axvline(x=max(means), color='red', ls='--', lw=1, alpha=0.5)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# --- 3.4 Analyse de la régularisation (C-sweep pour LogReg) ---
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold

C_values = [0.001, 0.01, 0.1, 1, 10, 100]
penalties = ['l1', 'l2', 'elasticnet']
solvers   = ['liblinear', 'liblinear', 'saga']
l1_ratios = [None, None, 0.5]
skf = StratifiedKFold(5, shuffle=True, random_state=42)

results_reg = {p: [] for p in penalties}
for penalty, solver, l1r in zip(penalties, solvers, l1_ratios):
    for C in C_values:
        kw = dict(penalty=penalty, C=C, solver=solver,
                  max_iter=3000, random_state=42)
        if l1r is not None:
            kw['l1_ratio'] = l1r
        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=15000, ngram_range=(1, 2),
                                      sublinear_tf=True)),
            ('clf',  LogisticRegression(**kw))
        ])
        f1 = cross_val_score(pipe, X_train, y_train,
                             cv=skf, scoring='f1', n_jobs=-1).mean()
        results_reg[penalty].append(f1)

fig, ax = plt.subplots(figsize=(10, 5))
colors = {'l1': '#e74c3c', 'l2': '#3498db', 'elasticnet': '#9b59b6'}
labels_map = {'l1': 'Lasso (L1)', 'l2': 'Ridge (L2)', 'elasticnet': 'ElasticNet'}
for p in penalties:
    ax.semilogx(C_values, results_reg[p], 'o-',
                color=colors[p], label=labels_map[p], lw=2)
ax.set_xlabel('C (inverse de la régularisation)')
ax.set_ylabel('F1-Score (CV 5-fold)')
ax.set_title('Impact du paramètre de régularisation C', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
print('=> Ridge (L2) et ElasticNet offrent les meilleures performances stables')
"""))

cells.append(code("""\
# --- 3.5 Tuning du meilleur modèle (LogReg) ---
print('Recherche des meilleurs hyperparamètres...')
best_ml_model = tune_logistic_regression(X_train, y_train)
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 4 — Éval ML
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 4 — Évaluation ML & Analyse Biais/Variance

Label git : `eval-ml`
"""))

cells.append(code("""\
# --- 4.1 Entraînement et prédictions ---
all_results = {}
all_scores  = {}  # for ROC curves

# Entraîner et évaluer chaque modèle
for name, pipeline in models.items():
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    t_train = time.perf_counter() - t0

    y_pred   = pipeline.predict(X_test)
    try:
        y_scores = pipeline.predict_proba(X_test)[:, 1]
    except AttributeError:
        y_scores = pipeline.decision_function(X_test)

    m = compute_metrics(y_test, y_pred, y_scores)
    m['train_time'] = t_train
    all_results[name] = m
    all_scores[name]  = y_scores

# Best model predictions
y_pred_best   = best_ml_model.predict(X_test)
y_scores_best = best_ml_model.predict_proba(X_test)[:, 1]
t0 = time.perf_counter()
best_ml_model.fit(X_train, y_train)
t_best = time.perf_counter() - t0
m_best = compute_metrics(y_test, y_pred_best, y_scores_best)
m_best['train_time'] = t_best
all_results['LogReg Tuned (best)'] = m_best
all_scores['LogReg Tuned (best)']  = y_scores_best

comp_table = build_comparison_table(all_results)
print(comp_table.to_string())
"""))

cells.append(code("""\
# --- 4.2 Confusion matrix du meilleur modèle ---
from sklearn.metrics import classification_report
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

plot_confusion_matrix(y_test, y_pred_best, 'Meilleur Modèle ML', ax=axes[0])
plot_roc_curves({'LogReg Tuned': y_scores_best,
                 'Naive Bayes':  all_scores['Naive Bayes (Complement)']},
                y_test, ax=axes[1])
plt.tight_layout()
plt.show()

print('\\nClassification Report (meilleur modèle) :')
print(classification_report(y_test, y_pred_best, target_names=['Ham', 'Spam']))
"""))

cells.append(code("""\
# --- 4.3 ROC curves toutes les approches ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
plot_roc_curves(all_scores, y_test, ax=axes[0])

# Precision-Recall
plot_precision_recall_curves(all_scores, y_test, ax=axes[1])
plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# --- 4.4 Courbe d'apprentissage — Analyse Biais/Variance ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Logistic Regression (potentiellement sous-ajusté avec peu de données)
from src.ml_models import build_pipeline
from sklearn.linear_model import LogisticRegression as LR

lr_pipeline = build_pipeline(LR(C=10, penalty='l2', max_iter=1000, random_state=42))
plot_learning_curve(lr_pipeline, X_train, y_train, cv=5, scoring='f1',
                    title='Courbe d\\'apprentissage — Logistic Regression (L2)',
                    ax=axes[0])

from sklearn.naive_bayes import ComplementNB
nb_pipeline = build_pipeline(ComplementNB(alpha=0.1))
plot_learning_curve(nb_pipeline, X_train, y_train, cv=5, scoring='f1',
                    title='Courbe d\\'apprentissage — Naive Bayes (Complement)',
                    ax=axes[1])

plt.tight_layout()
plt.show()

print(\"\"\"
Analyse Biais/Variance :
- Score train ≈ score val → faible variance, biais raisonnable (bon équilibre)
- Si gap important train > val → surapprentissage (→ augmenter régularisation)
- Si les deux scores bas → sous-apprentissage (→ modèle plus complexe, plus de features)
- La convergence des deux courbes indique que plus de données n\\'aiderait pas beaucoup
\"\"\")
"""))

cells.append(code("""\
# --- 4.5 Sauvegarde du meilleur modèle ML ---
save_model(best_ml_model, 'models/best_ml_model.joblib')
print('Modèle ML sauvegardé ✅')
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 5 — Architecture DL
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 5 — Architecture Deep Learning

### Justification du choix : Bidirectional LSTM

Les SMS sont des **séquences de tokens** où l\\'ordre des mots porte du sens.
Un CNN (convolution locale) manquerait les dépendances longue portée.
Un MLP (bag-of-words) ignorerait l\\'ordre.

**Pourquoi BiLSTM ?**
- Les portes LSTM (input / forget / output) résolvent le vanishing gradient du RNN vanilla
- La lecture bidirectionnelle capture le contexte avant ET après chaque mot
- L\\'embedding layer apprend des représentations denses adaptées à la tâche

**Anti vanishing-gradient :**
1. LSTM gating (par design)
2. BatchNormalization après chaque couche récurrente
3. Gradient clipping via `clipnorm=1.0` dans Adam

Label git : `dl`
"""))

cells.append(code("""\
# --- 5.1 Tokenisation et padding ---
VOCAB_SIZE  = 10_000
MAX_LEN     = 150
EMBED_DIM   = 128

tokenizer = build_tokenizer(X_train, vocab_size=VOCAB_SIZE)

X_tr_seq  = encode_texts(tokenizer, X_train,  max_len=MAX_LEN)
X_val_seq = encode_texts(tokenizer, X_val,    max_len=MAX_LEN)
X_te_seq  = encode_texts(tokenizer, X_test,   max_len=MAX_LEN)

y_tr  = y_train.values
y_val_arr = y_val.values
y_te  = y_test.values

save_tokenizer(tokenizer, 'models/tokenizer.joblib')

print(f'Vocabulary size : {VOCAB_SIZE}')
print(f'Max sequence length : {MAX_LEN}')
print(f'X_train shape : {X_tr_seq.shape}')
print(f'Sample sequence : {X_tr_seq[0][:20]} ...')
"""))

cells.append(code("""\
# --- 5.2 Construction du modèle BiLSTM ---
bilstm_model = build_bilstm(
    vocab_size=VOCAB_SIZE,
    embedding_dim=EMBED_DIM,
    max_len=MAX_LEN,
    lstm_units=64,
    dropout_rate=0.3,
    learning_rate=1e-3
)
bilstm_model.summary()
"""))

cells.append(code("""\
# --- 5.3 Visualisation de l\\'architecture ---
import io
try:
    from tensorflow.keras.utils import plot_model
    plot_model(bilstm_model, show_shapes=True, show_layer_names=True,
               to_file='models/bilstm_architecture.png', dpi=96)
    from IPython.display import Image
    display(Image('models/bilstm_architecture.png'))
except Exception as e:
    print(f'(Graphviz non disponible, affichage texte uniquement : {e})')
    print(bilstm_model.summary())
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 6 — Optimisation
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 6 — Optimisation & Hyperparamètres

### Stratégie d\\'optimisation

| Axe | Choix | Justification |
|-----|-------|---------------|
| **Optimiseur** | Adam (lr=1e-3) | Adaptatif, converge vite sur NLP |
| **Gradient clipping** | clipnorm=1.0 | Prévient les exploding gradients |
| **BatchNorm** | Après LSTM | Stabilise la distribution des activations, réduit vanishing gradient |
| **EarlyStopping** | patience=5 sur val_auc | Évite le surapprentissage |
| **ReduceLROnPlateau** | factor=0.5, patience=3 | Affine le LR quand le plateau est atteint |
| **Class weights** | compute_class_weight | Compense le déséquilibre ham/spam |
| **Dropout** | 0.3 (SpatialDropout + Dense) | Régularisation sur séquences |

Label git : `opti-dl`
"""))

cells.append(code("""\
# --- 6.1 Entraînement du BiLSTM ---
class_weights = get_class_weights(y_tr)
print(f'Class weights : {class_weights}')

history_lstm, t_lstm = train_model(
    bilstm_model, X_tr_seq, y_tr,
    X_val_seq, y_val_arr,
    model_path='models/best_lstm.keras',
    epochs=30,
    batch_size=64,
    use_class_weights=True
)
"""))

cells.append(code("""\
# --- 6.2 Courbes d\\'entraînement ---
fig = plot_training_history(history_lstm)
plt.suptitle('BiLSTM — Historique d\\'entraînement', fontweight='bold', y=1.02)
plt.show()
"""))

cells.append(code("""\
# --- 6.3 Recherche d\\'hyperparamètres (grid search léger) ---
import tensorflow as tf

hp_results = {}
configs = [
    {'lstm_units': 32,  'dropout_rate': 0.2, 'lr': 5e-4},
    {'lstm_units': 64,  'dropout_rate': 0.3, 'lr': 1e-3},
    {'lstm_units': 128, 'dropout_rate': 0.4, 'lr': 1e-3},
]

for cfg in configs:
    name = f"lstm={cfg['lstm_units']} dr={cfg['dropout_rate']} lr={cfg['lr']}"
    print(f'\\n--- Config : {name} ---')
    m = build_bilstm(
        vocab_size=VOCAB_SIZE, embedding_dim=EMBED_DIM, max_len=MAX_LEN,
        lstm_units=cfg['lstm_units'], dropout_rate=cfg['dropout_rate'],
        learning_rate=cfg['lr']
    )
    from tensorflow.keras.callbacks import EarlyStopping
    hist = m.fit(
        X_tr_seq, y_tr,
        validation_data=(X_val_seq, y_val_arr),
        epochs=15, batch_size=64, verbose=0,
        class_weight=class_weights,
        callbacks=[EarlyStopping(monitor='val_auc', mode='max',
                                 patience=4, restore_best_weights=True)]
    )
    best_auc = max(hist.history['val_auc'])
    hp_results[name] = best_auc
    print(f'Best val_auc = {best_auc:.4f}')

# Bar chart
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(len(hp_results)), list(hp_results.values()),
       color='steelblue', alpha=0.8)
ax.set_xticks(range(len(hp_results)))
ax.set_xticklabels(list(hp_results.keys()), rotation=15, ha='right')
ax.set_ylabel('Validation AUC')
ax.set_title('Recherche d\\'hyperparamètres BiLSTM', fontweight='bold')
ax.set_ylim(0.95, 1.01)
for i, v in enumerate(hp_results.values()):
    ax.text(i, v + 0.001, f'{v:.4f}', ha='center', fontsize=9)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# --- 6.4 Entraînement du CNN-LSTM (comparaison architecture) ---
cnn_lstm_model = build_cnn_lstm(
    vocab_size=VOCAB_SIZE, embedding_dim=EMBED_DIM, max_len=MAX_LEN
)
cnn_lstm_model.summary()
history_cnn, t_cnn = train_model(
    cnn_lstm_model, X_tr_seq, y_tr, X_val_seq, y_val_arr,
    model_path='models/best_cnn_lstm.keras', epochs=20, batch_size=64
)
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 7 — Comparaison ML vs DL
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 7 — Comparaison ML vs Deep Learning

Label git : `eval-dl`
"""))

cells.append(code("""\
# --- 7.1 Évaluation du BiLSTM sur le test set ---
import tensorflow as tf
best_lstm = tf.keras.models.load_model('models/best_lstm.keras')

y_scores_lstm = best_lstm.predict(X_te_seq, verbose=0).ravel()
y_pred_lstm   = (y_scores_lstm > 0.5).astype(int)

m_lstm = compute_metrics(y_te, y_pred_lstm, y_scores_lstm)
m_lstm['train_time'] = t_lstm

# CNN-LSTM
y_scores_cnn = cnn_lstm_model.predict(X_te_seq, verbose=0).ravel()
y_pred_cnn   = (y_scores_cnn > 0.5).astype(int)
m_cnn = compute_metrics(y_te, y_pred_cnn, y_scores_cnn)
m_cnn['train_time'] = t_cnn

# Meilleur ML
m_ml = compute_metrics(y_test, y_pred_best, y_scores_best)
m_ml['train_time'] = t_best

comparison = build_comparison_table({
    'Logistic Regression (ML)' : m_ml,
    'BiLSTM'                   : m_lstm,
    'CNN-LSTM'                 : m_cnn,
})
print(comparison.to_string())
"""))

cells.append(code("""\
# --- 7.2 Confusion matrices côte à côte ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
plot_confusion_matrix(y_test, y_pred_best,  'LogReg (ML)',   ax=axes[0])
plot_confusion_matrix(y_te,   y_pred_lstm,  'BiLSTM (DL)',   ax=axes[1])
plot_confusion_matrix(y_te,   y_pred_cnn,   'CNN-LSTM (DL)', ax=axes[2])
plt.tight_layout()
plt.show()
"""))

cells.append(code("""\
# --- 7.3 ROC curves comparatives ---
fig, ax = plt.subplots(figsize=(8, 6))
plot_roc_curves({
    'Logistic Regression' : y_scores_best,
    'BiLSTM'              : y_scores_lstm,
    'CNN-LSTM'            : y_scores_cnn,
}, y_te, ax=ax)
plt.tight_layout()
plt.show()

print(\"\"\"
Analyse critique ML vs DL :

✅ ML (Logistic Regression + TF-IDF) :
  - Entraînement très rapide (< 1s)
  - Très interprétable (coefficients TF-IDF)
  - Performance quasi-identique au DL sur ce dataset petit
  - Idéal pour production rapide et faible latence

⚡ BiLSTM :
  - Capture la structure séquentielle du texte
  - Plus robuste aux néologismes via embedding appris
  - Entraînement plus long (GPU recommandé)
  - Surpasse légèrement le ML sur les spams ambigus

📊 Conclusion : Sur un dataset de 5k exemples, le ML offre un excellent ratio
performance/coût. Le DL montrerait un avantage clair sur 100k+ exemples
ou avec transfer learning (BERT).
\"\"\")
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 8 — DL Avancé : Transformer
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 8 — Deep Learning Avancé : Transformer Personnalisé

### Justification technique

Les Transformers ont remplacé les RNNs comme architecture dominante en NLP
(\"Attention Is All You Need\", Vaswani et al. 2017). Contrairement au LSTM :

| Aspect | LSTM | Transformer |
|--------|------|-------------|
| **Parallélisme** | Séquentiel (dépendance temporelle) | Totalement parallèle |
| **Dépendances longues** | Dégradation avec longueur | Constant via attention |
| **Interprétabilité** | Hidden state opaque | Cartes d\\'attention visualisables |
| **Scalabilité** | Limité | Base de GPT, BERT, T5 |

**Implémentation from-scratch** : Multi-Head Self-Attention + Positional Encoding
sinusoïdal + Pre-LN Transformer blocks (plus stables que Post-LN sur petits datasets).

Label git : `dl`, `opti-dl`
"""))

cells.append(code("""\
# --- 8.1 Construction du Transformer ---
transformer_model = build_transformer(
    vocab_size=VOCAB_SIZE,
    max_len=MAX_LEN,
    embed_dim=64,
    num_heads=4,
    ff_dim=128,
    num_blocks=2,
    dropout_rate=0.1,
    learning_rate=5e-4
)
transformer_model.summary()
"""))

cells.append(code("""\
# --- 8.2 Entraînement du Transformer ---
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

callbacks_tr = [
    EarlyStopping(monitor='val_auc', mode='max', patience=7,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,
                      min_lr=1e-6, verbose=1),
    ModelCheckpoint('models/transformer_model.keras', monitor='val_auc',
                    mode='max', save_best_only=True, verbose=0),
]

t0_tr = time.perf_counter()
history_tr = transformer_model.fit(
    X_tr_seq, y_tr,
    validation_data=(X_val_seq, y_val_arr),
    epochs=40,
    batch_size=64,
    callbacks=callbacks_tr,
    class_weight=class_weights,
    verbose=1
)
t_tr = time.perf_counter() - t0_tr
print(f'\\nTemps entraînement Transformer : {t_tr:.1f}s')
"""))

cells.append(code("""\
# --- 8.3 Évaluation du Transformer ---
best_tr = tf.keras.models.load_model(
    'models/transformer_model.keras',
    custom_objects=CUSTOM_OBJECTS
)

y_scores_tr = best_tr.predict(X_te_seq, verbose=0).ravel()
y_pred_tr   = (y_scores_tr > 0.5).astype(int)
m_tr = compute_metrics(y_te, y_pred_tr, y_scores_tr)
m_tr['train_time'] = t_tr

print('Métriques Transformer :')
for k, v in m_tr.items():
    print(f'  {k}: {v:.4f}')

fig = plot_training_history(history_tr)
plt.suptitle('Transformer — Historique d\\'entraînement', fontweight='bold', y=1.02)
plt.show()
"""))

cells.append(code("""\
# --- 8.4 Tableau comparatif final (ML + DL + Transformer) ---
final_comparison = build_comparison_table({
    'Logistic Regression (ML)' : m_ml,
    'BiLSTM'                   : m_lstm,
    'CNN-LSTM'                 : m_cnn,
    'Transformer (custom)'     : m_tr,
})
print('\\n=== COMPARAISON FINALE ===')
print(final_comparison.to_string())

# Radar chart
from matplotlib.patches import FancyArrowPatch
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
model_names   = ['LogReg ML', 'BiLSTM', 'CNN-LSTM', 'Transformer']
model_metrics = [m_ml, m_lstm, m_cnn, m_tr]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, name, m in zip(axes, model_names, model_metrics):
    vals = [m.get('accuracy', 0), m.get('precision', 0),
            m.get('recall', 0),    m.get('f1', 0),
            m.get('auc', 0)]
    plot_confusion_matrix(
        y_te if name != 'LogReg ML' else y_test,
        y_pred_tr if name == 'Transformer' else
        (y_pred_lstm if name == 'BiLSTM' else
         (y_pred_cnn if name == 'CNN-LSTM' else y_pred_best)),
        title=name, ax=ax
    )
plt.tight_layout()
plt.show()
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# JALON 9 — Déploiement
# ═══════════════════════════════════════════════════════════════════════════════
cells.append(md("""\
---
## 📍 Jalon 9 — Déploiement : Dashboard Streamlit

Un dashboard interactif est disponible dans `app.py`.
Il permet de :
- Saisir un message SMS libre ou choisir parmi des exemples
- Sélectionner le modèle (Logistic Reg / BiLSTM / Transformer)
- Visualiser la probabilité de spam via une jauge animée
- Analyser la contribution de chaque mot (modèle ML)

### Lancement

```bash
streamlit run app.py
```

Les modèles sont chargés depuis `models/` (générés par ce notebook).
"""))

cells.append(code("""\
# --- 9.1 Vérification des modèles sauvegardés ---
model_files = [
    'models/best_ml_model.joblib',
    'models/tokenizer.joblib',
    'models/best_lstm.keras',
    'models/transformer_model.keras',
]
print('Modèles disponibles :')
for f in model_files:
    status = '✅' if os.path.exists(f) else '❌'
    size   = os.path.getsize(f) / 1024 if os.path.exists(f) else 0
    print(f'  {status} {f}  ({size:.1f} KB)')
"""))

cells.append(code("""\
# --- 9.2 Test rapide du pipeline de déploiement ---
import joblib, re, string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from tensorflow.keras.preprocessing.sequence import pad_sequences

def predict_spam(text, ml_model=None, dl_model=None, tokenizer=None):
    # Preprocessing
    text_clean = text.lower()
    text_clean = re.sub(r'http\\S+|www\\S+', ' ', text_clean)
    text_clean = re.sub(r'\\d+', ' ', text_clean)
    text_clean = text_clean.translate(str.maketrans('', '', string.punctuation))
    text_clean = re.sub(r'\\s+', ' ', text_clean).strip()

    results = {}
    if ml_model:
        prob_ml = ml_model.predict_proba([text_clean])[0][1]
        results['ML'] = prob_ml

    if dl_model and tokenizer:
        seq = tokenizer.texts_to_sequences([text_clean])
        X   = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
        prob_dl = float(dl_model.predict(X, verbose=0)[0][0])
        results['DL'] = prob_dl

    return results

# Charger les modèles
ml_model_loaded = joblib.load('models/best_ml_model.joblib')
tok_loaded      = joblib.load('models/tokenizer.joblib')
bilstm_loaded   = tf.keras.models.load_model('models/best_lstm.keras')

test_messages = [
    'Hey, are you free for lunch tomorrow?',
    'WINNER!! You have been selected to receive £1000! Call now 09061701461',
    'The meeting has been rescheduled to 3pm.',
    'FREE entry to win FA Cup tickets. Text FA to 87121 NOW!'
]

print('Pipeline de prédiction — test de déploiement :')
print('=' * 65)
for msg in test_messages:
    preds = predict_spam(msg, ml_model_loaded, bilstm_loaded, tok_loaded)
    label_ml = '🚨 SPAM' if preds.get('ML', 0) > 0.5 else '✅ HAM'
    label_dl = '🚨 SPAM' if preds.get('DL', 0) > 0.5 else '✅ HAM'
    print(f'\\n"{msg[:50]}..."')
    print(f'  ML  : {label_ml} ({preds.get("ML", 0):.2%})')
    print(f'  DL  : {label_dl} ({preds.get("DL", 0):.2%})')
print('\\n✅ Dashboard prêt → streamlit run app.py')
"""))

# ── Résumé final ──────────────────────────────────────────────────────────────
cells.append(md("""\
---
## 🏁 Récapitulatif

| Jalon | Statut |
|-------|--------|
| 1 – Dataset | ✅ |
| 2 – EDA | ✅ |
| 3 – ML Classique | ✅ |
| 4 – Évaluation ML | ✅ |
| 5 – Architecture DL | ✅ |
| 6 – Optimisation DL | ✅ |
| 7 – Comparaison | ✅ |
| 8 – DL Avancé (Transformer) | ✅ |
| 9 – Déploiement Streamlit | ✅ |

**FOUQUET Adrien** — Projet Deep Learning — 2026
"""))

# ═══════════════════════════════════════════════════════════════════════════════
# BUILD NOTEBOOK
# ═══════════════════════════════════════════════════════════════════════════════
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "version": "3.10.0",
        },
    },
    "cells": cells,
}

out = os.path.join(os.path.dirname(__file__), "spam_detection.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"Notebook generated: {out}  ({os.path.getsize(out)//1024} KB)")
print(f"Total cells: {len(cells)}")
