from src.helpers import remove_outliers_iqr, rbo
from src.io import read_table, match
from src.profile_data import indexDuplicates, columnDuplicates, missingValues, plot_distribution_table, plot_histogram, plot_scatterplot_by, analyze_outliers, feature_boxplot_bysample, feature_boxplot_byfeature, plot_sex_by_type
from src.preprocess import log2_transform, median_center
from src.unsupervised_viz import plot_tsne, plot_clustermap
from src.feature_selection import top_features_anova, top_features_mrmr, plot_anova_f_scores_with_mrmr_rank
from src.models import train_logistic_regression, train_random_forest, train_svm
import pandas as pd
import numpy as np

#########################################
#Reading in Data
#########################################


#Read clinical and expression data, and match by sample ID.
clinical = read_table('data/tbl_clinical.csv')
expr = read_table('data/celldata_miRNAs_4analysis.csv')
clinical, expr = match(clinical, expr)

#Add additional column to clinical data indicating whether the sample is from a midgut tumor or not, based on the "location" column.
clinical["Midgut_status"] = clinical["Location"].apply(
    lambda x: "midgut" if x == "midgut" else "non-midgut"
)



#########################################
#Data Profiling
#########################################


#### Check for duplicates and missing values ####

#Check for duplicate samples and features
print(indexDuplicates(expr))
print(columnDuplicates(expr))

#Check for missing values in each column
missingValues(clinical)
missingValues(expr)


#### Demographic distribution of samples ####

#Sex distribution, overall and by Type
plot_distribution_table(clinical, "Sex", "Sex Distribution")
plot_sex_by_type(clinical, title="Sex Distribution by Type")

#Age distribution, overall and by Type
plot_histogram(clinical, "Age", "Age Distribution", binsize=5)
plot_histogram(clinical, "Age", "Age Distribution: Appendiceal", binsize=5, type="Appendiceal")
plot_histogram(clinical, "Age", "Age Distribution: Ileal", binsize=5, type="Ileal")
plot_histogram(clinical, "Age", "Age Distribution: Pancreatic", binsize=5, type="Pancreatic")
plot_histogram(clinical, "Age", "Age Distribution: Rectal", binsize=5, type="Rectal")


#### Check for Batch Effects ####

#Plot "Qubit Concentration" by "Year Embedded", grouped by "Type", "Midgut_status" and "Month embedded"
plot_scatterplot_by(df=clinical, column="Qubit Concentration (ng/ul)", columnby="Year embedded", title="Grouped by Primary Site", groupby="Type" )
plot_scatterplot_by(df=clinical, column="Qubit Concentration (ng/ul)", columnby="Year embedded", title="Grouped by Midgut Status", groupby="Midgut_status" )
plot_scatterplot_by(df=clinical, column="Qubit Concentration (ng/ul)", columnby="Year embedded", title="Grouped by Month Embedded", groupby="Month embedded" )


#### Flag Outliers ####

#Outliers in terms of Qubit Concentration, and how they relate to other variables
analyze_outliers(clinical, column="Qubit Concentration (ng/ul)", title="Outliers in Qubit Concentration", otherinfo=["Year embedded", "Month embedded", "Type", "Midgut_status"])
#Confirmation that the column "Total RNA" has the same set of outliers as "Qubit Concentration (ng/ul)"
print(f"the column \"Total RNA\" has the same set of outliers as \"Qubit Concentration (ng/ul)\": {remove_outliers_iqr(clinical, 'Qubit Concentration (ng/ul)', k = 1.5).equals(remove_outliers_iqr(clinical, ['Total RNA', 'Qubit Concentration (ng/ul)'], k=1.5))}")

#Box plot of feature values by sample, highlighting outliers in "Qubit Concentration (ng/ul)"
feature_boxplot_bysample(clinical,expr, outlier_column="Qubit Concentration (ng/ul)")

#Box plot of feature values by feature, removing outliers
feature_boxplot_byfeature(clinical, expr,removeOutliers=True)




#########################################
#Preprocessing
#########################################


#### Log Transformation ####

#Apply log2 transformation to expression data
expr_log2 = log2_transform(expr)

#Repeat box plot of feature values by feature, removing outliers
#feature_boxplot_byfeature(clinical, expr_log2, dataModified="After Log2 Transformation ", removeOutliers=True)


#### Median Centering ####

#Apply median centering to expression data
expr_log2_medcentered = median_center(expr_log2)

#Repeat box plot of feature values by feature, removing outliers
feature_boxplot_byfeature(clinical, expr_log2_medcentered, dataModified="After Log2 Transformation and Median Centering ", removeOutliers=True)




#### T-SNE ####


plot_tsne(expr_log2_medcentered, clinical, [10, 20, 30], grouping_col="Midgut_status") 
plot_tsne(expr_log2_medcentered, clinical, [10, 20, 30], grouping_col="Type") 


#### Clustering and Heatmap ####

#Distance Metric: Correlation
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="correlation", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="correlation", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="correlation", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="correlation", linkage_meth="complete", grouping_col="Midgut_status")

#Distance Metric: Cosine
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="cosine", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="cosine", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="cosine", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="cosine", linkage_meth="complete", grouping_col="Midgut_status")

#Distance Metric: Euclidean
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="ward", grouping_col="Type")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="complete", grouping_col="Midgut_status")
plot_clustermap(expr_log2_medcentered, clinical, dis_metric="euclidean", linkage_meth="ward", grouping_col="Midgut_status")




#########################################
#Feature Selection
#########################################


#Anova F-test and mRMR to identify top 30 features discriminating Midgut_status (midgut vs non-midgut)
top30_anova = top_features_anova(expr_log2_medcentered, clinical, topk=30)
top30_mrmr = top_features_mrmr(expr_log2_medcentered, clinical, topk=30)

#Rank-Biased Overlap (RBO) measures similarity between the top 30 features selected by ANOVA and mRMR 
l1 = top30_anova["feature"].tolist()
l2 = top30_mrmr["feature"].tolist()
rbo_score = rbo(l1, l2, p=0.9)
print(rbo_score)

#Plot ANOVA F-scores and label each point with its mRMR rank
plot_anova_f_scores_with_mrmr_rank(
    top30_anova,
    top30_mrmr["feature"].tolist()
)

#Start with top 10 features from ANOVA
N = 10
top_features = top30_anova["feature"].head(N).tolist()
expr_topN = expr_log2_medcentered[top_features]


#### Clustering and Heatmap Again ####

#Distance Metric: Correlation
plot_clustermap(expr_topN, clinical, dis_metric="correlation", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="correlation", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="correlation", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_topN, clinical, dis_metric="correlation", linkage_meth="complete", grouping_col="Midgut_status")

#Distance Metric: Cosine
plot_clustermap(expr_topN, clinical, dis_metric="cosine", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="cosine", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="cosine", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_topN, clinical, dis_metric="cosine", linkage_meth="complete", grouping_col="Midgut_status")

#Distance Metric: Euclidean
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="average", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="complete", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="ward", grouping_col="Type")
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="average", grouping_col="Midgut_status")
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="complete", grouping_col="Midgut_status")
plot_clustermap(expr_topN, clinical, dis_metric="euclidean", linkage_meth="ward", grouping_col="Midgut_status")




#########################################
#Model Training and Evaluation
#########################################


X = expr_topN
y = clinical["Midgut_status"]


#### Linear Regression ####

results_lr = train_logistic_regression(X, y, n_splits=5, random_state=42)


# Inspect feature importance
model = results_lr["pipeline"].named_steps["model"]
coefs = pd.Series(model.coef_[0], index=X.columns).sort_values()
print(coefs)


#### Random Forest ####

results_rf = train_random_forest(X, y, n_splits=5, random_state=42)
print(results_rf["importances"])


#### SVM ####

results_svm = train_svm(X, y, n_splits=5, random_state=42)

