import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from node2vec import Node2Vec
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE, trustworthiness
from sklearn.preprocessing import normalize
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, silhouette_samples
from pathlib import Path

pd.set_option("display.width", 200)

DIMENSIONS = 64
WALK_LENGTH = 30
NUM_WALKS = 100
P, Q = 1, 1                  # neutral walks, no extra tuning
SEED, CHECK_SEED = 42, 7
K_MAIN = 5                   # same k as in clustering.py
K_LIST = [3, 4, 5, 6, 7, 8]  # k values to experiment with
K_ALL = 6                    # same number as the Louvain communities
TOP_N = 5
FOCUS = ["Internal Medicine", "Dentist", "Independent Medical Examiner"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
VIS_DIR = PROJECT_DIR / "visualizations" / "embedding"
OUT_DIR = DATA_DIR / "embedding"
for d in (VIS_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

COMPANY = "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name"
SPECIALTY = "Covered_Recipient_Specialty_1"

# Same graph as network.py: company-specialty edges weighted by log(1 + total amount)
cs = pd.read_csv(DATA_DIR / "aggregates" / "company_specialty.csv", keep_default_na=False)
cs = cs[cs["total_amount"] > 0].copy()
cs["weight"] = np.log1p(cs["total_amount"])
G = nx.from_pandas_edgelist(cs, COMPANY, SPECIALTY, edge_attr="weight")
specialties = sorted(cs[SPECIALTY].unique())
companies = sorted(cs[COMPANY].unique())
nodes = specialties + companies
print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")

def train(seed):
    n2v = Node2Vec(G, dimensions=DIMENSIONS, walk_length=WALK_LENGTH, num_walks=NUM_WALKS, p=P, q=Q,
                   weight_key="weight", workers=1, seed=seed, quiet=True)
    model = n2v.fit(window=10, min_count=1, seed=seed)
    return pd.DataFrame([model.wv[n] for n in nodes], index=nodes)

def kmeans(x, k):
    return KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(x)

def compare(text, a, b):
    print(f"  {text}: ARI = {adjusted_rand_score(a, b):.3f}, NMI = {normalized_mutual_info_score(a, b):.3f}")

emb, emb2 = train(SEED), train(CHECK_SEED)  # the second run (other seed) is only used for the stability check
spec_emb, spec_emb2 = emb.loc[specialties], emb2.loc[specialties]

# The clusterings from clustering.py: A = original 10 features, B = 4 numeric features, C = 4 numeric + cash share (k=5)
versions = pd.read_csv(DATA_DIR / "clustering" / "specialty_clusters_all_versions.csv", keep_default_na=False)
versions = versions.set_index(SPECIALTY)[["cluster_A", "cluster_B", "cluster_C"]]  # the sets at k=5 (the CSV also has the best-k columns)
versions = versions.rename(columns=lambda c: c.replace("cluster_", "")).reindex(specialties)
ok = versions.notna().all(axis=1).values  # specialties that exist in both tables
louvain = pd.read_csv(DATA_DIR / "network" / "nodes.csv", keep_default_na=False).set_index("node")["community"]

# Main clustering in the embedding space and its agreement with A, B, C and the Louvain communities
spec_labels = kmeans(spec_emb, K_MAIN)
all_labels = kmeans(emb.loc[nodes], K_ALL)
print(f"\nnode2vec K-means (k={K_MAIN}) on specialties: silhouette = {silhouette_score(spec_emb, spec_labels):.3f}, "
      f"sizes = {np.bincount(spec_labels).tolist()}")
print("\nAgreement (0 = none, 1 = identical):")
for v in versions:
    compare(f"specialties: node2vec vs set {v}", versions.loc[ok, v].values, spec_labels[ok])
compare("all nodes: node2vec vs Louvain", louvain.reindex(nodes).values, all_labels)
for v in versions:
    print(f"\nSet {v} (rows) vs node2vec (columns), k={K_MAIN}:")
    print(pd.crosstab(versions.loc[ok, v].values, spec_labels[ok], rownames=[f"set {v}"], colnames=["node2vec"]).to_string())

# Experiment with k: what changes and what stays constant
print("\nnode2vec K-means on specialties for different k "
      "(ARI_A/B/C = agreement with each clustering version, stability = agreement between the two training seeds):")
rows = []
for k in K_LIST:
    lab = kmeans(spec_emb, k)
    row = {"k": k, "silhouette": silhouette_score(spec_emb, lab), "smallest_cluster": np.bincount(lab).min(),
           "stability": adjusted_rand_score(lab, kmeans(spec_emb2, k))}
    row.update({f"ARI_{v}": adjusted_rand_score(versions.loc[ok, v].values, lab[ok]) for v in versions})
    rows.append(row)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"\nStability of the other clusterings (seed {SEED} vs seed {CHECK_SEED}):")
compare(f"specialties, k={K_MAIN}", spec_labels, kmeans(spec_emb2, K_MAIN))
compare(f"all nodes, k={K_ALL}", all_labels, kmeans(emb2.loc[nodes], K_ALL))

print(f"\nSpecialties per node2vec cluster (k={K_MAIN}):")
for c in range(K_MAIN):
    print(f"\nCluster {c} ({(spec_labels == c).sum()} specialties):")
    print([s for s, l in zip(specialties, spec_labels) if l == c])

# Nearest neighbors (cosine similarity) of the focus specialties, with the clusters of A, B, C
unit = pd.DataFrame(normalize(spec_emb), index=specialties)
for s in FOCUS:
    sims = (unit @ unit.loc[s]).drop(s).nlargest(TOP_N).to_frame("cosine").join(versions)
    print(f"\nClosest specialties to {s} (its clusters in A/B/C: {versions.loc[s].tolist()}):\n", sims.round(3).to_string())

# Figure 1: 2D map of the specialties, the same points colored by A, B, C and by node2vec
xy = TSNE(n_components=2, perplexity=15, random_state=SEED).fit_transform(spec_emb)
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
panels = [(f"Set {v}", versions[v].fillna(-1).values) for v in versions] + [(f"node2vec K-means (k={K_MAIN})", spec_labels)]
for ax, (title, labels) in zip(axes.ravel(), panels):
    ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=45)
    for s in FOCUS:
        ax.annotate(s, xy[specialties.index(s)], fontsize=8)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig(VIS_DIR / "embedding_specialties_map.png", dpi=150)
plt.close()

# Figure 2: 2D map of all nodes, colored by Louvain community
xy_all = TSNE(n_components=2, perplexity=30, random_state=SEED).fit_transform(emb.loc[nodes])
colors = louvain.reindex(nodes).values
is_spec = np.arange(len(nodes)) < len(specialties)
fig, ax = plt.subplots(figsize=(11, 9))
ax.scatter(xy_all[~is_spec, 0], xy_all[~is_spec, 1], c=colors[~is_spec], cmap="tab10", s=8, alpha=0.5)
ax.scatter(xy_all[is_spec, 0], xy_all[is_spec, 1], c=colors[is_spec], cmap="tab10", s=60, marker="s", edgecolors="k")
ax.set_title("node2vec map of all nodes: companies (dots), specialties (squares); color = Louvain community")
ax.axis("off")
plt.tight_layout()
plt.savefig(VIS_DIR / "embedding_all_nodes_map.png", dpi=150)
plt.close()

# Text description of the two figures (so the results can be read without the images)
# The 2D positions of a t-SNE map are arbitrary, only the closeness of points means something
print("\n[Figure embedding_specialties_map.png] t-SNE map of the specialties. 4 panels = the same points colored by set A, B, C and by node2vec.")
print(f"Map reliability (trustworthiness, 1 = neighbors in the map are real neighbors): {trustworthiness(spec_emb, xy, n_neighbors=5):.3f}")
print("How well the colors form separate groups (silhouette: 1 = clearly separate, 0 = mixed, below 0 = wrong group), "
      "in the 64-dimensional embedding and in the 2D map:")
sims = pd.DataFrame(normalize(spec_emb) @ normalize(spec_emb).T, index=specialties, columns=specialties)
rows = []
for title, labels in panels:
    lab = np.asarray(labels)[ok]
    rows.append({"panel": title, "silhouette_embedding": silhouette_score(spec_emb[ok], lab, metric="cosine"),
                 "silhouette_2D_map": silhouette_score(xy[ok], lab)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("For each cluster: mean cosine similarity inside the cluster vs to the other specialties (a bigger gap = a tighter cluster):")
rows = []
for title, labels in panels:
    lab = np.asarray(labels)
    for c in sorted(set(lab[ok])):
        inside, outside = ok & (lab == c), ok & (lab != c)
        if inside.sum() > 1:
            within = sims.values[np.ix_(inside, inside)]
            rows.append({"panel": title, "cluster": c, "size": int(inside.sum()),
                         "within": (within.sum() - len(within)) / (len(within) * (len(within) - 1)),
                         "to_others": sims.values[np.ix_(inside, outside)].mean()})
rows = pd.DataFrame(rows)
rows["gap"] = rows["within"] - rows["to_others"]
print(rows.round(3).to_string(index=False))

# Sanity check: do specialties that are close in the embedding really share paying companies?
payers = cs.groupby(SPECIALTY)[COMPANY].agg(set)
jaccard = lambda a, b: len(payers[a] & payers[b]) / len(payers[a] | payers[b])
near = [jaccard(s, n) for s in specialties for n in sims[s].drop(s).nlargest(TOP_N).index]
rng = np.random.default_rng(SEED)
rand = [jaccard(*rng.choice(specialties, 2, replace=False)) for _ in range(2000)]
print(f"\nShare of paying companies two specialties have in common (0 = none, 1 = all): "
      f"nearest {TOP_N} in the embedding = {np.mean(near):.3f}, random pairs = {np.mean(rand):.3f}")

print("\n[Figure embedding_all_nodes_map.png] t-SNE map of all nodes (dots = companies, squares = specialties), colored by Louvain community.")
all_emb = emb.loc[nodes]
print(f"Map reliability (trustworthiness): {trustworthiness(all_emb, xy_all, n_neighbors=5):.3f}")
kind = np.where(is_spec, "specialty", "company")
print("Silhouette (embedding / 2D map) of: Louvain communities = "
      f"{silhouette_score(all_emb, colors, metric='cosine'):.3f} / {silhouette_score(xy_all, colors):.3f}, "
      f"node2vec K-means (k={K_ALL}) = {silhouette_score(all_emb, all_labels, metric='cosine'):.3f} / {silhouette_score(xy_all, all_labels):.3f}, "
      f"company vs specialty = {silhouette_score(all_emb, kind, metric='cosine'):.3f} / {silhouette_score(xy_all, kind):.3f}")
unit_all = pd.DataFrame(normalize(all_emb) @ normalize(all_emb).T, index=nodes, columns=nodes)
share_companies = np.mean([(unit_all[s].drop(s).nlargest(TOP_N).index.isin(companies)).mean() for s in specialties])
print(f"Share of a specialty's {TOP_N} nearest nodes that are companies: {share_companies:.2f} "
      f"(companies are {len(companies) / (len(nodes) - 1):.2f} of all other nodes)")
sil = pd.DataFrame({"community": colors, "silhouette": silhouette_samples(all_emb, colors, metric="cosine"), "specialty": is_spec})
print("Per Louvain community (nodes, specialties among them, mean silhouette in the embedding):")
print(sil.groupby("community").agg(nodes=("silhouette", "size"), specialties=("specialty", "sum"), mean_silhouette=("silhouette", "mean")).round(3).to_string())

# One CSV: embeddings and cluster labels (training is slow, so we save it)
out = emb.loc[nodes].copy()
out.columns = [f"dim_{i}" for i in range(DIMENSIONS)]
out.insert(0, "kind", ["specialty"] * len(specialties) + ["company"] * len(companies))
out["specialty_cluster"] = pd.Series(spec_labels, index=specialties)  # empty for companies
out["all_nodes_cluster"] = all_labels
out.index.name = "node"
out.to_csv(OUT_DIR / "embeddings.csv")
print("\nSaved embeddings.csv to", OUT_DIR, "and figures to", VIS_DIR)