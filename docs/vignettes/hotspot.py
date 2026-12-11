# %% [markdown]
# # Hotspot gene modules
#
# Hotspot (DeTomaso and Yosef, 2021) asks which genes vary smoothly over the
# cell neighbour graph, then groups those genes into modules by their local
# correlations. `sb.tl.hotspot_autocor`, `sb.tl.hotspot_gene_cor` and
# `sb.tl.hotspot_modules` are the bixverse Rust implementation, in the base
# install. They read raw counts and the `sc.pp.neighbors` graph, and write to
# `var` and `uns` the way a scanpy tool would.
#
# Data: the raw PBMC 3k counts from scanpy's datasets. One capture, 2,700
# cells.

# %%
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc

import scbix as sb

adata = sc.datasets.pbmc3k()
adata.var_names_make_unique()
sc.pp.filter_genes(adata, min_cells=10)
adata.layers["counts"] = adata.X.copy()
adata

# %% [markdown]
# ## The graph
#
# Hotspot scores genes over a kNN graph, built here the usual scanpy way from
# log-normalised expression. The counts stay untouched in `layers["counts"]`,
# which is what Hotspot models.

# %%
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=30)
sc.pp.neighbors(adata, n_neighbors=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2)

# %% [markdown]
# ## Autocorrelation
#
# Every gene gets Geary's C, a Z-score under the null model (`danb`, the
# depth-adjusted negative binomial, by default), a p-value and a BH FDR. Genes
# tied to the graph score high; noise sits around zero.

# %%
sb.tl.hotspot_autocor(adata, verbose=False)
adata.var.sort_values("hotspot_z", ascending=False).filter(like="hotspot").head()

# %% [markdown]
# ## Pairwise correlations
#
# Pair correlations cost memory in the square of the gene count, so only the
# autocorrelated genes go in: here the 500 with the highest Z-score among
# those at FDR below 5%.

# %%
top = adata.var.query("hotspot_fdr < 0.05").nlargest(500, "hotspot_z").index
sb.tl.hotspot_gene_cor(adata, genes=top, verbose=False)
adata.uns["hotspot"]["gene_cor"]["z"].shape

# %% [markdown]
# ## Modules
#
# Average-linkage clustering of the pair Z-scores, cut where pairs stop being
# significant. Modules smaller than `min_size` are dropped. This step reads
# only the stored Z-scores, so it reruns instantly at another threshold.

# %%
sb.tl.hotspot_modules(adata, min_size=15)
adata.var["hotspot_module"].value_counts()

# %% [markdown]
# The Z-scores ordered by module show the blocks.

# %%
res = adata.uns["hotspot"]["gene_cor"]
modules = adata.var.loc[res["genes"], "hotspot_module"].astype(float).to_numpy()
order = np.argsort(np.nan_to_num(modules, nan=np.inf), kind="stable")
fig, ax = plt.subplots(figsize=(5, 4.5))
im = ax.imshow(res["z"][np.ix_(order, order)], cmap="RdBu_r", vmin=-8, vmax=8)
ax.set(xticks=[], yticks=[], title="Pair Z-scores by module")
fig.colorbar(im, ax=ax, shrink=0.8)
plt.show()

# %% [markdown]
# A per-cell score for each module, here scanpy's `score_genes` on the
# log-normalised data, shows where each module is active.

# %%
names = []
for m in adata.var["hotspot_module"].cat.categories:
    genes = adata.var_names[adata.var["hotspot_module"] == m]
    name = f"module_{m}"
    sc.tl.score_genes(adata, genes, score_name=name)
    names.append(name)
sc.pl.umap(adata, color=["leiden", *names], ncols=3, cmap="viridis")
