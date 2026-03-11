import numpy as np
import pandas as pd
from src.helpers import create_pseudocount

def log2_transform(df):
    #Apply log2 transformation with the pseudocount
    df_log2 = np.log2(df + create_pseudocount(df))
    return df_log2

#Median-center each sample (row) by subtracting the median expression value of that sample from each feature value in that sample.
def median_center(df):
    return(df.sub(df.median(axis=1), axis=0))
