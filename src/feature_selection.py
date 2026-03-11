import pandas as pd
from sklearn.feature_selection import f_classif
import matplotlib.pyplot as plt
from mrmr import mrmr_classif


def top_features_anova(expr: pd.DataFrame, clin: pd.DataFrame, topk: int = 30) -> pd.DataFrame:
    """Top-k features discriminating Midgut_status (midgut vs non-midgut) via ANOVA F-test."""

    # keep only midgut / non-midgut
    keep = clin["Midgut_status"].isin(["midgut", "non-midgut"])
    expr = expr.loc[keep].dropna(axis=1)
    clin = clin.loc[keep]

    # drop constant features
    expr = expr.loc[:, expr.nunique() > 1]

    # ANOVA F-test
    f_scores, pvals = f_classif(expr.values, (clin["Midgut_status"] == "midgut").astype(int).values)

    return (pd.DataFrame({"feature": expr.columns, "F": f_scores, "p_value": pvals})
              .sort_values(["p_value", "F"], ascending=[True, False])
              .head(topk)
              .reset_index(drop=True))


def top_features_mrmr(expr: pd.DataFrame, clin: pd.DataFrame, topk: int = 30) -> pd.DataFrame:

    # keep only midgut / non-midgut
    keep = clin["Midgut_status"].isin(["midgut", "non-midgut"])
    expr = expr.loc[keep].dropna(axis=1)
    clin = clin.loc[keep]

    # drop constant features
    expr = expr.loc[:, expr.nunique() > 1]

    #Turns into binary classification problem: midgut vs non-midgut
    y = (clin["Midgut_status"] == "midgut").astype(int)

    selected, relevance, redundancy = mrmr_classif(
        X=expr,
        y=y,
        K=topk,
        return_scores=True
    )



    return pd.DataFrame({
        "feature": selected,
        "relevance": [relevance[f] for f in selected]
    })

    



def plot_anova_f_scores_with_mrmr_rank(
    anova_top_df: pd.DataFrame,
    mrmr_ranked_features: list[str]
) -> None:
    """
    Plot ANOVA F-scores and label each point with its mRMR rank.

    Parameters
    ----------
    anova_top_df : pd.DataFrame
        DataFrame with columns:
        - 'feature'
        - 'F'
        - 'p_value'

    mrmr_ranked_features : list[str]
        Features ranked by mRMR in order, best to worst.
        Example: ["featA", "featB", "featC", ...]
    """
    # map feature -> mRMR rank
    mrmr_rank_map = {feature: rank for rank, feature in enumerate(mrmr_ranked_features, start=1)}

    x = range(1, len(anova_top_df) + 1)
    y = anova_top_df["F"]

    plt.figure(figsize=(10, 5))
    plt.plot(x, y, marker="o")
    plt.xlabel("ANOVA feature rank")
    plt.ylabel("F-score")
    plt.title("ANOVA top feature F-scores\n(labels = mRMR rank)")
    plt.xticks(range(1, len(anova_top_df) + 1))

    # annotate each point with mRMR rank
    for i, (_, row) in enumerate(anova_top_df.iterrows(), start=1):
        feature = row["feature"]
        f_score = row["F"]
        mrmr_rank = mrmr_rank_map.get(feature, "NA")  # if feature not found in mRMR list

        plt.annotate(
            str(mrmr_rank),
            (i, f_score),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center"
        )

    plt.tight_layout()
    plt.show()