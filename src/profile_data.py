from src.helpers import remove_outliers_iqr, index_of_outliers_iqr
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Patch


#Check for sample duplicates 
def indexDuplicates(df):
    return("Sample duplicates: " + str(df.index.duplicated().any()))

#Check for feature duplicates
def columnDuplicates(df):
    return("Feature duplicates: " + str(df.columns.duplicated().any()))

def missingValues(df):
    for column in df.columns:
        missingValues = df[column].isna().sum()
        if missingValues > 0:
            print(f"{column}: {missingValues} missing values")


# Create a table plot showing the distribution of values in a specified column.
def plot_distribution_table(df, column, title):

    # Build summary table
    table_data = df[column].fillna("Missing").value_counts()
    table_data = table_data.reset_index()
    table_data.columns = [column.capitalize(), "Count"]
    table_data["Percent"] = (table_data["Count"] / table_data["Count"].sum() * 100).round(1)
    table_data["Count (%)"] = table_data["Count"].astype(str) + " (" + table_data["Percent"].astype(str) + "%)"
    table_data = table_data[[column.capitalize(), "Count (%)"]]

    # Make figure
    fig, ax = plt.subplots(figsize=(4, 1.2 + 0.4 * len(table_data)))
    ax.axis("off")

    table = ax.table(
        cellText=table_data.values,
        colLabels=table_data.columns,
        loc="center",
        cellLoc="center"
    )

    # Style
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.4)

    # Title
    plt.title(title, fontsize=12, pad=12)

    plt.tight_layout()
    plt.show()


def plot_sex_by_type(df, title):
    """
    Plot a table showing sex counts grouped by the 'Type' column.
    """
    # Create cross-tabulation
    table_data = pd.crosstab(df['Type'], df['Sex'], dropna=False)
    table_data = table_data.reset_index()
    
    # Convert to format suitable for table plot
    # Melt to have Type, sex, count
    melted = table_data.melt(id_vars='Type', var_name='Sex', value_name='Count')
    melted['Count (%)'] = melted['Count'].astype(str) + " (" + (melted['Count'] / melted.groupby('Type')['Count'].transform('sum') * 100).round(1).astype(str) + "%)"
    melted = melted[['Type', 'Sex', 'Count (%)']]
    
    # Sort by Type
    melted = melted.sort_values('Type')
    
    # Make figure
    fig, ax = plt.subplots(figsize=(6, 1.2 + 0.4 * len(melted)))
    ax.axis("off")

    table = ax.table(
        cellText=melted.values,
        colLabels=melted.columns,
        loc="center",
        cellLoc="center"
    )

    # Style
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.4)

    # Title
    plt.title(title, fontsize=12, pad=12)

    plt.tight_layout()
    plt.show()


# Create a histogram plot showing the distribution of values in a specified column.
def plot_histogram(df, column, title, binsize, type=None):

    data = df[column].dropna()

    if type:
        data = data[df["Type"] == type]

    if data.empty:
        print("No valid data to plot.")
        return

    bins = np.arange(data.min(), data.max() + binsize, binsize)

    plt.figure(figsize=(6, 4))
    plt.hist(data, bins=bins, edgecolor="black")
    plt.xlabel(column.capitalize())
    plt.ylabel("Count")
    plt.title(title)
    plt.tight_layout()
    plt.show()


# Create a scatterplot showing the relationship between two specified columns,
# optionally grouping points by a third column.
# If `groupby` is numeric it will be binned into four categories.
def plot_scatterplot_by(df, column, columnby, title, groupby=None):
    # select relevant columns and drop rows with missing values
    cols = [columnby, column]
    if groupby:
        cols.append(groupby)
    df = df[cols].dropna()

    # remove outliers based solely on the primary y-column
    plot_df = remove_outliers_iqr(df, column)
    print(f"Removed {len(df) - len(plot_df)} outliers based on IQR method before plotting {column} by {columnby}")

    x = plot_df[columnby]
    y = plot_df[column].astype(float)

    # handle grouping
    hue = None
    if groupby:
        hue = plot_df[groupby]
        # if numeric, turn into 4 evenly-spaced bins with min/max aligned to data
        if pd.api.types.is_numeric_dtype(hue):
            bins = np.linspace(hue.min(), hue.max(), 5)  # 5 edges for 4 bins
            hue = pd.cut(hue, bins=bins)
        hue = hue.astype(str)  # ensure categorical for plotting

    # small horizontal jitter so overlapping points separate
    rng = np.random.default_rng(42)
    x_jittered = x + rng.normal(0, 0.15, size=len(x))

    plt.figure(figsize=(8, 5))
    if hue is not None:
        sns.scatterplot(x=x_jittered, y=y, hue=hue, palette="tab10", alpha=0.8)
        plt.legend(title=groupby.capitalize(), bbox_to_anchor=(1.05, 1), loc="upper left")
    else:
        plt.scatter(x_jittered, y, alpha=0.8)

    plt.title(title)
    plt.xlabel(columnby.capitalize())
    plt.ylabel(column.capitalize())
    plt.tight_layout()
    plt.show()


def analyze_outliers(df, column, title, otherinfo=None):
    cleaned = remove_outliers_iqr(df[[column]].dropna(), column)
    # original df rows that were considered outliers (dropna because helper
    # removes missing values early)
    outliers = df.loc[df.index.difference(cleaned.index)].dropna(subset=[column])

    
    if outliers.empty:
        print(f"No outliers detected in '{column}' using IQR method")
        return

    if otherinfo:
        outliers = outliers[[column] + otherinfo]  
    else:
        outliers = outliers[[column]]

    # Make figure
    fig, ax = plt.subplots(figsize=(4, 1.2 + 0.4 * len(outliers)))
    ax.axis("off")

    table = ax.table(
        cellText=outliers.values,
        colLabels=outliers.columns,
        loc="center",
        cellLoc="center"
    )

    # Style
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.4)

    # Title
    plt.title(title, fontsize=12, pad=12)

    plt.tight_layout()
    plt.show()


def feature_boxplot_bysample(clin, expr, outlier_column):
    
    clin["Month embedded"] = clin["Month embedded"].astype(float) / 12
    clin["Date"] = clin["Year embedded"].astype(float) + clin["Month embedded"]

    outliers = index_of_outliers_iqr(clin, outlier_column, k=1.5)
    clin["outlier"] = clin.index.isin(outliers)

    merged = clin[["Date", "outlier"]].merge(expr, left_index=True, right_index=True)
    merged = merged.sort_values("Date")

    outlier_flag = merged["outlier"]
    expr = merged.drop(columns=["Date", "outlier"])

    legend_handles = [
    Patch(facecolor="red", edgecolor="black",
          label=f"Red boxplots = outliers in {outlier_column}")
    ]

    plt.figure(figsize=(12, 6))
    bp = plt.boxplot(expr.T, labels=expr.index, showfliers=False, patch_artist=True)

    for box, flag in zip(bp["boxes"], outlier_flag):
        if flag:
            box.set_facecolor("red")

    plt.xticks(rotation=90)
    plt.xlabel("Sample")
    plt.ylabel("Expression")
    plt.title("microRNA Expression Distributions by Sample, Organized by Date Embedded")
    plt.legend(handles=legend_handles)
    plt.tight_layout()
    plt.show()

def feature_boxplot_byfeature(clin, expr, dataModified="", removeOutliers=False):
    plot_expr = expr.copy()

    if removeOutliers:
        variances = plot_expr.var(axis=0)
        q1 = variances.quantile(0.25)
        q3 = variances.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        keep_features = variances[(variances >= lower) & (variances <= upper)].index
        n_removed = plot_expr.shape[1] - len(keep_features)

        plot_expr = plot_expr[keep_features]

    plt.figure(figsize=(14, 6))
    plt.boxplot(
        plot_expr,
        showfliers=False
    )

    if(removeOutliers):
        title = (f"Expression Distributions by Feature {dataModified}({n_removed} Outlier Features Removed)")
    else:
        title = ("Expression Distributions by Feature (All Features)")

    plt.xticks(rotation=90)
    plt.tick_params(axis="x", which="both", bottom=True, labelbottom=False)
    plt.xlabel("Feature")
    plt.ylabel("Expression")
    plt.title(title)
    plt.tight_layout()
    plt.show()
