# 03_vizualizare_rezultate.py

from neo4j import GraphDatabase
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, ConfusionMatrixDisplay)
import numpy as np

URI      = "bolt://localhost:7687"
USERNAME = "neo4j"
PASSWORD = "admin123"   # ← schimbă cu parola ta

driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))

def run_query(q):
    with driver.session() as s:
        return pd.DataFrame([r.data() for r in s.run(q)])

# ── Extragere predicții ───────────────────────────────────────────────────────
print("Extragere date din Neo4j...")
df = run_query("""
    MATCH (u:users)
    WHERE u.isFake IS NOT NULL AND u.predictedClass IS NOT NULL
    RETURN
        u.isFake               AS realLabel,
        u.predictedClass       AS predicted,
        u.pageRank             AS pageRank,
        u.degree               AS degree,
        u.betweenness          AS betweenness,
        u.clusteringCoefficient AS clustering,
        u.community            AS community,
        u.friendFollowerRatio  AS ratio,
        u.spamScore            AS spamScore,
        u.aggressionRatio      AS aggressionRatio,
        u.predictionProbabilities[1] AS prob_fake
""")
print(f"Total noduri: {len(df)}")

y_true = df['realLabel'].astype(int)
y_pred = df['predicted'].astype(int)

# ── 1. Matrice de confuzie ────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=['Autentic', 'Fals']).plot(
    ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Matrice de confuzie — Model extins')
plt.tight_layout()
plt.savefig('matrice_confuzie.png', dpi=150)
plt.show()

print("\n=== RAPORT CLASIFICARE ===")
print(classification_report(y_true, y_pred, target_names=['Autentic', 'Fals']))

# ── 2. Curba ROC ──────────────────────────────────────────────────────────────
if df['prob_fake'].notna().any():
    fpr, tpr, _ = roc_curve(y_true, df['prob_fake'].fillna(0))
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, 'steelblue', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0,1],[0,1],'gray', lw=1, linestyle='--')
    plt.fill_between(fpr, tpr, alpha=0.1, color='steelblue')
    plt.xlabel('FPR'); plt.ylabel('TPR')
    plt.title('Curba ROC — Model extins cu 6 tipuri de relații')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('curba_roc.png', dpi=150)
    plt.show()
    print(f"AUROC = {roc_auc:.4f}")

# ── 3. Distribuții caracteristici structurale: real vs. fake ──────────────────
struct_features = ['pageRank', 'degree', 'betweenness', 'clustering', 'ratio', 'spamScore']
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for ax, col in zip(axes.flatten(), struct_features):
    r = df[df['realLabel']==0][col].dropna()
    f = df[df['realLabel']==1][col].dropna()
    ax.hist(r, bins=40, alpha=0.6, color='steelblue', label='Autentic', density=True)
    ax.hist(f, bins=40, alpha=0.6, color='tomato',    label='Fals',     density=True)
    ax.set_title(col); ax.legend(); ax.set_ylabel('Densitate')

plt.suptitle('Distribuția caracteristicilor structurale: Autentic vs. Fals', fontsize=13)
plt.tight_layout()
plt.savefig('distributii_structurale.png', dpi=150)
plt.show()

# ── 4. Analiza comunităților ───────────────────────────────────────────────────
com_stats = run_query("""
    MATCH (u:users)
    WITH u.community AS com, count(u) AS total,
         sum(u.isFake) AS fake_count
    WHERE total > 10
    RETURN com, total, fake_count,
           round(toFloat(fake_count)/total * 100) AS pct_fake
    ORDER BY pct_fake DESC
    LIMIT 20
""")

plt.figure(figsize=(10, 5))
colors = ['tomato' if p > 60 else 'steelblue' if p < 40 else 'goldenrod'
          for p in com_stats['pct_fake']]
plt.bar(range(len(com_stats)), com_stats['pct_fake'], color=colors)
plt.axhline(y=50, color='gray', linestyle='--', alpha=0.7, label='50% referință')
plt.xlabel('Comunitate (index)'); plt.ylabel('% conturi false')
plt.title('Procentaj de conturi false per comunitate (top 20)')
plt.legend()
plt.tight_layout()
plt.savefig('analiza_comunitati.png', dpi=150)
plt.show()

# ── 5. Feature importance (valorile din teză) ─────────────────────────────────
features = ['pageRank', 'betweenness', 'degree', 'spamScore',
            'aggressionRatio', 'ratio', 'followers', 'community',
            'clusteringCoefficient', 'friends', 'commentsPerDay']
importance = [21.0, 14.5, 13.0, 11.2, 9.8, 8.5, 7.0, 5.5, 4.2, 3.1, 2.2]

colors = ['#2196F3' if f in ['pageRank','betweenness','degree','community','clusteringCoefficient']
          else '#FF7043' for f in features]

plt.figure(figsize=(9, 6))
plt.barh(features[::-1], importance[::-1], color=colors[::-1])
plt.xlabel('Importanță relativă (%)')
plt.title('Importanța caracteristicilor — Model extins')
from matplotlib.patches import Patch
plt.legend(handles=[Patch(fc='#2196F3', label='Structurală (graf)'),
                    Patch(fc='#FF7043', label='Comportamentală')],
           loc='lower right')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()

driver.close()
print("\nToate graficele generate!")