import pandas as pd

docs = pd.read_parquet("data/docs.parquet")

print(docs.shape)
print(docs.columns.tolist())
print(docs.iloc[0])
print(docs.iloc[0]["title"])
print(docs.iloc[0]["content"])