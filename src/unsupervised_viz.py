import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import silhouette_score, silhouette_samples

from src.helpers import make_group_color_map


def plot_tsne(expr_log2_medcentered, meta, perp_values, grouping_col="Type"):
    """
    Compute and plot t-SNE visualizations of log2-transformed, median-centered miRNA expression data
    for multiple perplexity values in a side-by-side layout.
    
    Parameters
    ----------
    expr_log2_medcentered : pd.DataFrame
        Log2-transformed, median-centered expression data
    meta : pd.DataFrame
        Metadata with sample information, must contain the grouping column
    perp_values : list or int
        Perplexity value(s) to use for t-SNE. If int, will be converted to list.
    grouping_col : str, optional
        Name of the column in meta to use for coloring the points. Default is 'Type'.
    """
    # Convert single value to list
    if isinstance(perp_values, int):
        perp_values = [perp_values]
    
    # Calculate dynamic font size based on number of subplots
    title_fontsize = max(8, 14 - 2 * len(perp_values))
    
    # Create subplots
    fig, axes = plt.subplots(1, len(perp_values), figsize=(6 * len(perp_values), 5))
    
    # Handle single subplot case (axes is not array)
    if len(perp_values) == 1:
        axes = [axes]
    
    labels = meta[grouping_col]
    
    for idx, perp in enumerate(perp_values):
        # T-SNE on the log2-transformed, median-centered data
        tsne = TSNE(
            n_components=2,
            perplexity=perp,      # try 5–50 depending on sample size
            learning_rate="auto",
            init="pca",
            random_state=42
        )

        expr_log2_medcentered_tsne = tsne.fit_transform(expr_log2_medcentered)

        # Plot T-SNE results colored by type
        group_color_map = make_group_color_map(meta[grouping_col])
        labels = meta[grouping_col]

        ax = axes[idx]
        for group in labels.unique():
            group_idx = labels == group
            ax.scatter(
                expr_log2_medcentered_tsne[group_idx, 0],
                expr_log2_medcentered_tsne[group_idx, 1],
                label=group,
                s=60,
                alpha=0.8,
                color=group_color_map[group]
            )

        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title("Perplexity: {}. KL divergence: {:.4f}. Num Iterations: {}".format(
            perp, tsne.kl_divergence_, tsne.n_iter_), fontsize=title_fontsize)
        ax.legend()

        print("t-SNE perplexity:", perp, "-> KL divergence:", tsne.kl_divergence_, "with Iterations:", tsne.n_iter_)

    plt.subplots_adjust(top=0.9)
    plt.tight_layout()
    plt.show()







def plot_clustermap(expr_log2_medcentered, meta, dis_metric, linkage_meth, grouping_col="Type"):
    """
    Create a hierarchical clustermap of log2-transformed, median-centered miRNA expression data
    with samples colored by a specified grouping column.
    
    Parameters
    ----------
    expr_log2_medcentered : pd.DataFrame
        Log2-transformed, median-centered expression data
    meta : pd.DataFrame
        Metadata with sample information
    grouping_col : str, optional
        Name of the column in meta to use for coloring the rows. Default is 'Type'.
    """
    # Create color palette for grouping_col
    #labels = meta[grouping_col]
    #unique_groups = labels.unique()
    #colors = sns.color_palette("husl", len(unique_groups))
    #group_color_map = dict(zip(unique_groups, colors))
    
    labels = meta[grouping_col]
    group_color_map = make_group_color_map(labels)
    row_colors = labels.map(group_color_map)

    # --- Silhouette for the row clustering used in the clustermap ---
    X = expr_log2_medcentered
    # Same hierarchical clustering settings as clustermap
    Z = linkage(X, method=linkage_meth, metric=dis_metric)
    # Cut dendrogram into flat clusters
    t = meta[grouping_col].nunique()
    cluster_labels = fcluster(Z, t=t, criterion="maxclust")
    # Correlation distance matrix for silhouette
    D = squareform(pdist(X, metric=dis_metric))
    # Overall silhouette score
    sil_score = silhouette_score(D, cluster_labels, metric="precomputed")


    g = sns.clustermap(
        expr_log2_medcentered,
        method=linkage_meth,
        metric=dis_metric,
        cmap="vlag",
        figsize=(12, 10),
        xticklabels=False,   # too many miRNAs usually
        yticklabels=False,
        row_colors=row_colors
    )

    g.figure.subplots_adjust(top=0.9)
    g.figure.suptitle(
        "Samples Clustered Using "
        + rf"$\bf{{{dis_metric.replace('_', ' ').title()}}}$"
        + " Similarity Metric and "
        + rf"$\bf{{{linkage_meth.replace('_', ' ').title()}}}$"
        + " Linkage Method (Silhouette Score: {:.3f} for {} Clusters)".format(sil_score, t)
    )

    # Add legend for row colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color, label=group)
        for group, color in group_color_map.items()
    ]    
    g.ax_heatmap.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5), frameon=True)

    plt.tight_layout()
    plt.show()


    