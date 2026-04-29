# 01_eda.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data_unique.csv')
df.columns = ['UserId', 'abuseReports', 'rejectedRequests', 'requestsNotAccepted',
              'friends', 'followers', 'likesToUnknown', 'commentsPerDay', 'isFake']

print("=== STRUCTURA ===")
print(df.shape)
print(df.dtypes)

print("\n=== VALORI LIPSĂ ===")
print(df.isnull().sum())

print("\n=== STATISTICI ===")
print(df.describe().T[['mean','std','min','max']])

print("\n=== DISTRIBUȚIE CLASE ===")
print(df['isFake'].value_counts())

# ── Distribuții per clasă ──────────────────────────────────────────────────────
features = ['abuseReports', 'rejectedRequests', 'requestsNotAccepted',
            'friends', 'followers', 'likesToUnknown', 'commentsPerDay']

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, col in enumerate(features):
    real = df[df['isFake'] == 0][col]
    fake = df[df['isFake'] == 1][col]
    axes[i].hist(real, bins=30, alpha=0.6, color='steelblue', label='Real', density=True)
    axes[i].hist(fake, bins=30, alpha=0.6, color='tomato',    label='Fake', density=True)
    axes[i].set_title(col)
    axes[i].legend()

axes[-1].set_visible(False)
plt.suptitle('Distribuția atributelor: Real vs. Fake', fontsize=14)
plt.tight_layout()
plt.savefig('eda_distributii.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvat: eda_distributii.png")

# ── Matrice de corelație ───────────────────────────────────────────────────────
corr = df[features + ['isFake']].corr()
plt.figure(figsize=(9, 7))
mask = pd.DataFrame(False, index=corr.index, columns=corr.columns)
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, mask=mask)
plt.title('Matricea de corelație')
plt.tight_layout()
plt.savefig('eda_corelatie.png', dpi=150, bbox_inches='tight')
plt.show()
print("Salvat: eda_corelatie.png")