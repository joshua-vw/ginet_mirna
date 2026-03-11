import pandas as pd
import numpy as np
import seaborn as sns


def remove_outliers_iqr(df, columns, k=1.5):
    if isinstance(columns, str):
        columns = [columns]

    filtered_df = df.copy()
    for column in columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        filtered_df = filtered_df[(filtered_df[column] >= lower) & (filtered_df[column] <= upper)]
    
    return filtered_df

def index_of_outliers_iqr(df, columns, k=1.5):
    if isinstance(columns, str):
        columns = [columns]

    outlier_indices = set()
    for column in columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - k * iqr
        upper = q3 + k * iqr
        outliers = df[(df[column] < lower) | (df[column] > upper)].index
        outlier_indices.update(outliers)
    
    return list(outlier_indices)

def create_pseudocount(expr):
    #Create a pseudocount based on 10% of the 1st percentile of non-zero, finite values in the expression data
    expr_numpy = expr.apply(pd.to_numeric, errors="coerce").to_numpy()
    expr_nonzerovals = expr_numpy[(expr_numpy > 0) & np.isfinite(expr_numpy)]
    pseudocount = 0.1 * np.percentile(expr_nonzerovals, 1)

    return pseudocount



def make_group_color_map(labels, palette="husl", sort_groups=True, dropna=True):
    """
    Create a consistent color mapping for categorical labels.

    Parameters
    ----------
    labels : pd.Series or array-like
        Group labels.
    palette : str or list, default "husl"
        Seaborn palette name (or compatible palette spec).
    sort_groups : bool, default True
        Whether to sort unique groups before assigning colors.
    dropna : bool, default True
        Whether to exclude NaN values from the mapping.

    Returns
    -------
    group_color_map : dict
        Mapping from group label -> RGB color tuple.
    """
    labels_series = labels if hasattr(labels, "dropna") else pd.Series(labels)

    unique_groups = labels_series.dropna().unique() if dropna else labels_series.unique()

    if sort_groups:
        unique_groups = sorted(unique_groups)

    colors = sns.color_palette(palette, len(unique_groups))
    group_color_map = dict(zip(unique_groups, colors))

    return group_color_map


def rbo(list1, list2, p=0.9):
    """
    Rank-Biased Overlap (finite-list approximation).

    Parameters
    ----------
    list1, list2 : list
        Ranked lists, highest-ranked item first.
    p : float
        Persistence parameter in (0, 1).
        Higher p = more weight on deeper ranks.
        Common choices: 0.8 to 0.98

    Returns
    -------
    float
        RBO similarity score in [0, 1].
    """
    if not (0 < p < 1):
        raise ValueError("p must be between 0 and 1")

    k = max(len(list1), len(list2))
    seen1, seen2 = set(), set()
    cumulative = 0.0

    for d in range(1, k + 1):
        if d <= len(list1):
            seen1.add(list1[d - 1])
        if d <= len(list2):
            seen2.add(list2[d - 1])

        overlap_d = len(seen1 & seen2)
        agreement_d = overlap_d / d
        cumulative += agreement_d * (p ** (d - 1))

    return (1 - p) * cumulative