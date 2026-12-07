# %% [markdown]
# # Doublets and metacells
#
# `sb.tl.scdblfinder` and `sb.tl.seacells` are the bixverse Rust
# implementations of scDblFinder and SEACells, in the base install. Both read
# from and write to AnnData the way a scanpy tool would, so the steps in between
# are plain scanpy.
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
from scbix.tl import ScdblfinderParams, SeacellsParams

adata = sc.datasets.pbmc3k()
adata.var_names_make_unique()
adata.layers["counts"] = adata.X.copy()
adata

# %% [markdown]
# ## Doublets
#
# scDblFinder wants raw counts and reads `layers["counts"]` by default. CSR or
# CSC, any integer or float dtype, as long as the values are non-negative
# integers. Canonical uint32 input is passed to Rust without a copy; this
# float32 matrix is cast once.

# %%
sb.tl.scdblfinder(adata, verbose=False)
adata.obs.filter(like="scDblFinder").head()

# %% [markdown]
# The calls go to `obs["scDblFinder"]`, the scores to the `_score`, `_cxds`
# and `_weighted` columns. The threshold, the detected rate and the parameters
# that produced them go to `uns`.

# %%
info = adata.uns["scDblFinder"]
info["threshold"], info["detected_doublet_rate"], adata.obs["scDblFinder"].sum()

# %% [markdown]
# Options go through `ScdblfinderParams`, whose fields and defaults match
# `bixverse.params.ScdblfinderParams`. With several captures in one object,
# `group_by="sample"` scores each one independently. PBMC 3k has a single
# capture, so here it's just a fixed doublet rate:

# %%
sb.tl.scdblfinder(
    adata,
    scdblfinder_params=ScdblfinderParams(expected_doublet_rate=0.025),
    key_added="scDblFinder_fixed",
    verbose=False,
)
adata.obs[["scDblFinder", "scDblFinder_fixed"]].sum()

# %% [markdown]
# The usual scanpy run to see where the doublets sit.

# %%
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.pca(adata, n_comps=30)
sc.pp.neighbors(adata)
sc.tl.umap(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2)

adata.obs["doublet"] = adata.obs["scDblFinder"].map({True: "doublet", False: "singlet"})
sc.pl.umap(adata, color=["leiden", "scDblFinder_score", "doublet"], ncols=3)

# %% [markdown]
# ## Metacells
#
# Drop the doublets, then fit SEACells on the PCA. SEACells only needs the
# embedding in `obsm`. A C-contiguous float32 embedding is borrowed, anything
# else is cast once. Roughly one metacell per 75 cells is the usual target.

# %%
singlets = adata[~adata.obs["scDblFinder"]].copy()
n_sea_cells = singlets.n_obs // 75
sb.tl.seacells(singlets, seacells_params=SeacellsParams(n_sea_cells=n_sea_cells))
singlets.obs["seacells"].value_counts().describe()

# %% [markdown]
# Assignments go to `obs["seacells"]` as a categorical. `uns["seacells"]`
# holds every parameter, the archetype cell of each metacell, the RSS history
# and whether the fit converged within `max_iter`.

# %%
fit = singlets.uns["seacells"]
fit["n_metacells_realized"], fit["n_iter"], fit["converged"]

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
sc.pl.umap(
    singlets,
    color="seacells",
    ax=axes[0],
    show=False,
    legend_loc=None,
    title="SEACells assignments",
)
archetypes = singlets[fit["archetype_obs_names"]].obsm["X_umap"]
axes[0].scatter(*archetypes.T, c="black", s=12)
axes[1].plot(np.arange(len(fit["rss"])), fit["rss"])
axes[1].set(xlabel="iteration", ylabel="RSS", title="Fit")
plt.tight_layout()

# %% [markdown]
# Summed raw counts per metacell are one scanpy call away, ready for whatever
# wants less sparse profiles.

# %%
metacells = sc.get.aggregate(singlets, by="seacells", func="sum", layer="counts")
metacells

# %% [markdown]
# ## Elsewhere
#
# The other tools in `scbix.tl` come from sibling packages, and their vignettes
# live there:
#
# - [NEBULA on AnnData](https://bixverse.github.io/edge-rs/vignettes/nebula_anndata/)
#   (edge-rs) for `sb.tl.nebula`.
# - [The bonsai-rs guide](https://bixverse.github.io/bonsai-rs/guide/) for
#   `sb.tl.sanity` and `sb.tl.bonsai`.
# - [The manifolds-rs vignettes](https://bixverse.github.io/manifolds-rs/) for
#   the estimators behind `sb.tl.umap` and `sb.tl.tsne`.
