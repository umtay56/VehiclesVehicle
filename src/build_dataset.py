"""Creates the shared data files: data/clean.parquet and data/split_indices.csv.gz."""
import common as c

def main():
    df, steps = c.clean(c.load_raw())
    data = c.build_features(df)
    split = c.make_split(data)
    data.to_parquet(c.DATA_DIR / "clean.parquet", index=False)
    split.to_csv(c.DATA_DIR / "split_indices.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})
    steps.to_csv(c.RESULTS_DIR / "cleaning_steps.csv", index=False)
    return data, split, steps

if __name__ == "__main__":
    data, split, steps = main()
    print(steps.to_string(index=False))
    print(split["fold"].value_counts().sort_index())
