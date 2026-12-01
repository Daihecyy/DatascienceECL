import pandas as pd
from utils import write_embeddings

write_embeddings()
df = pd.read_pickle("embeddings_minilm.pkl")
print(df)
