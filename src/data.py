import pandas as pd

# Function to read datasets automatically
def read_raw_csv(path, **options):
    df = pd.read_csv(path, **options)
    return df
