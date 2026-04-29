# 02_generate_relationships.py
# Generează 6 tipuri de relații bazate pe datele reale din CSV

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

df = pd.read_csv('data_unique.csv')
df.columns = ['UserId', 'abuseReports', 'rejectedRequests', 'requestsNotAccepted',
              'friends', 'followers', 'likesToUnknown', 'commentsPerDay', 'isFake']

print(f"Date încărcate: {len(df)} utilizatori")

# ─────────────────────────────────────────────────────────────────────────────
# PASUL 1: Clustering K-Means pe toate atributele comportamentale
# ─────────────────────────────────────────────────────────────────────────────
features = ['abuseReports', 'rejectedRequests', 'requestsNotAccepted',
            'friends', 'followers', 'likesToUnknown', 'commentsPerDay']

X = StandardScaler().fit_transform(df[features])
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X)

print("\nClustere K-Means (5 clustere comportamentale):")
for c in sorted(df['cluster'].unique()):
    sub = df[df['cluster'] == c]
    print(f"  Cluster {c}: {len(sub)} useri, {sub['isFake'].mean()*100:.1f}% fake")

# Salvează clusterele pentru import Neo4j
df[['UserId', 'cluster']].to_csv('user_clusters.csv', index=False)
print("Salvat: user_clusters.csv")

# ─────────────────────────────────────────────────────────────────────────────
# Helper: generare perechi unice în cadrul unui grup
# ─────────────────────────────────────────────────────────────────────────────
def sample_pairs(ids_array, max_pairs=2000):
    ids = np.array(ids_array)
    if len(ids) < 2:
        return pd.DataFrame(columns=['src', 'tgt'])
    n = max_pairs * 3
    src = np.random.choice(ids, size=n)
    tgt = np.random.choice(ids, size=n)
    mask = src != tgt
    src, tgt = src[mask], tgt[mask]
    pairs = np.unique(np.sort(np.stack([src, tgt], axis=1), axis=1), axis=0)
    pairs = pairs[:max_pairs]
    return pd.DataFrame({'src': pairs[:, 0], 'tgt': pairs[:, 1]})

# ─────────────────────────────────────────────────────────────────────────────
# REL 1: SAME_CLUSTER — utilizatori în același cluster comportamental
# ─────────────────────────────────────────────────────────────────────────────
same_cluster_rels = []
for c in sorted(df['cluster'].unique()):
    sub = df[df['cluster'] == c]
    pairs = sample_pairs(sub['UserId'].values, max_pairs=2000)
    same_cluster_rels.append(pairs)
    print(f"  SAME_CLUSTER [{c}]: {len(pairs)} relații")

rel_same_cluster = pd.concat(same_cluster_rels, ignore_index=True)
rel_same_cluster.to_csv('rel_SAME_CLUSTER.csv', index=False)
print(f"Salvat: rel_SAME_CLUSTER.csv  ({len(rel_same_cluster):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# REL 2: TARGETS — conturi cu spam intens (likesToUnknown > 750)
#         → conturi populare (followers > 750)
# ─────────────────────────────────────────────────────────────────────────────
high_liker  = df[df['likesToUnknown'] > 750]['UserId'].values.copy()
high_follow = df[df['followers'] > 750]['UserId'].values.copy()
np.random.shuffle(high_liker)
np.random.shuffle(high_follow)

n = min(4000, len(high_liker), len(high_follow))
src = np.random.choice(high_liker, size=n)
tgt = np.random.choice(high_follow, size=n)
rel_targets = pd.DataFrame({'src': src, 'tgt': tgt})
rel_targets = rel_targets[rel_targets['src'] != rel_targets['tgt']].drop_duplicates()
rel_targets.to_csv('rel_TARGETS.csv', index=False)
print(f"Salvat: rel_TARGETS.csv  ({len(rel_targets):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# REL 3: IN_BOT_NETWORK — rețea de boți potențiali
#         (abuseReports > 700 ȘI rejectedRequests > 700)
# ─────────────────────────────────────────────────────────────────────────────
bot_candidates = df[
    (df['abuseReports'] > 700) & (df['rejectedRequests'] > 700)
]
print(f"\nCandidat boți (abuse>700 & rejected>700): {len(bot_candidates)}")

rel_bot = sample_pairs(bot_candidates['UserId'].values, max_pairs=3000)
rel_bot.to_csv('rel_IN_BOT_NETWORK.csv', index=False)
print(f"Salvat: rel_IN_BOT_NETWORK.csv  ({len(rel_bot):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# REL 4: SPAM_SIMILAR — comportament de spam de intensitate similară
#         (likesToUnknown în același bucket de 100)
# ─────────────────────────────────────────────────────────────────────────────
df['spamBucket'] = (df['likesToUnknown'] / 100).astype(int)
spam_rels = []
for bucket in sorted(df['spamBucket'].unique()):
    sub = df[df['spamBucket'] == bucket]
    pairs = sample_pairs(sub['UserId'].values, max_pairs=500)
    spam_rels.append(pairs)

rel_spam = pd.concat(spam_rels, ignore_index=True)
rel_spam.to_csv('rel_SPAM_SIMILAR.csv', index=False)
print(f"Salvat: rel_SPAM_SIMILAR.csv  ({len(rel_spam):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# REL 5: FOLLOWER_INFLUENCE — conturi influente → audiențe mici
#         (followers > 800 → followers < 200)
# ─────────────────────────────────────────────────────────────────────────────
influencers = df[df['followers'] > 800]['UserId'].values
audience    = df[df['followers'] < 200]['UserId'].values

n = 3000
src_inf = np.random.choice(influencers, size=n * 2)
tgt_aud = np.random.choice(audience,    size=n * 2)
rel_influence = pd.DataFrame({'src': src_inf, 'tgt': tgt_aud})
rel_influence = rel_influence[rel_influence['src'] != rel_influence['tgt']].drop_duplicates()[:n]
rel_influence.to_csv('rel_FOLLOWER_INFLUENCE.csv', index=False)
print(f"Salvat: rel_FOLLOWER_INFLUENCE.csv  ({len(rel_influence):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# REL 6: REJECTION_NETWORK — conturi care trimit masiv cereri respinse
#         (requestsNotAccepted > 800)
# ─────────────────────────────────────────────────────────────────────────────
high_rejected = df[df['requestsNotAccepted'] > 800]
rel_rejection = sample_pairs(high_rejected['UserId'].values, max_pairs=2000)
rel_rejection.to_csv('rel_REJECTION_NETWORK.csv', index=False)
print(f"Salvat: rel_REJECTION_NETWORK.csv  ({len(rel_rejection):,} relații)")

# ─────────────────────────────────────────────────────────────────────────────
# SUMAR FINAL
# ─────────────────────────────────────────────────────────────────────────────
total = (len(rel_same_cluster) + len(rel_targets) + len(rel_bot) +
         len(rel_spam) + len(rel_influence) + len(rel_rejection))
print(f"\n{'='*50}")
print(f"TOTAL RELAȚII GENERATE: {total:,}")
print(f"  SAME_CLUSTER:       {len(rel_same_cluster):>6,}")
print(f"  TARGETS:            {len(rel_targets):>6,}")
print(f"  IN_BOT_NETWORK:     {len(rel_bot):>6,}")
print(f"  SPAM_SIMILAR:       {len(rel_spam):>6,}")
print(f"  FOLLOWER_INFLUENCE: {len(rel_influence):>6,}")
print(f"  REJECTION_NETWORK:  {len(rel_rejection):>6,}")
print(f"\nCopiază toate fișierele CSV în folderul Import al Neo4j!")