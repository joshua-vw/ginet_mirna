from pathlib import Path
import pandas as pd
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]


#Input path as a String and Read into a DataFrame.
def read_table(path):

    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path)

#Match clinical and expression data by sample ID, and return as DataFrames.
def match(clinical, expr):
    
    clinical = clinical.set_index(clinical.columns[1])

    expr = expr.set_index(expr.columns[0])
    expr = expr.T

    if(not expr.index.equals(clinical.index)):
        raise ValueError(f"Sample IDs do not match between clinical and expression data.")
    else:
        return clinical, expr

    

