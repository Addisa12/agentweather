"""Step 12: feature store on MongoDB Atlas.

Pipelines write with save() and read with load().
Each document is one hour; the UTC timestamp is the unique _id,
so running the script again never creates duplicates.
"""
import os

import pandas as pd
from pymongo import MongoClient, ReplaceOne

DB_NAME = "agentweather"
BATCH = 1000
REFRESH_HOURS = 72  # recent rows are rewritten so new targets get filled in


def database():
    # The connection string is a secret and is never written in the code
    client = MongoClient(os.environ["MONGODB_URI"], tz_aware=True)
    return client[DB_NAME]


def save(df, name, db):
    """Insert or update rows. Only new and recent rows after the first run."""
    collection = db[name]
    latest = collection.find_one(sort=[("_id", -1)])
    if latest:
        since = latest["_id"] - pd.Timedelta(hours=REFRESH_HOURS)
        df = df[df.index >= since]

    clean = df.astype(object).where(df.notna(), None)  # NaN becomes null
    docs = [
        {"_id": time.to_pydatetime(), **row}
        for time, row in zip(df.index, clean.to_dict("records"))
    ]
    for start in range(0, len(docs), BATCH):
        batch = docs[start : start + BATCH]
        collection.bulk_write(
            [ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in batch]
        )
        print(f"  {name}: {start + len(batch)} / {len(docs)}")


def load(name, db):
    """Read a whole collection back as a time-indexed DataFrame."""
    df = pd.DataFrame(list(db[name].find().sort("_id", 1)))
    df["_id"] = pd.to_datetime(df["_id"], utc=True)
    df = df.set_index("_id").rename_axis("time")
    return df.astype(float)


def main():
    db = database()
    for name, path in [
        ("raw_observations", "data/raw.csv"),
        ("features", "data/features.csv"),
    ]:
        df = pd.read_csv(path, parse_dates=["time"], index_col="time")
        save(df, name, db)
        stored = load(name, db)
        print(f"{name}: {len(stored)} rows in MongoDB, newest {stored.index.max()}")


if __name__ == "__main__":
    main()
