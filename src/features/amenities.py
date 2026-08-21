import pandas as pd
from collections import Counter

df = pd.read_csv("data/processed/featured.csv")

# Split each row's amenities into a list
def parse_amenities(text):
    if pd.isna(text):
        return []
    return [a.strip() for a in text.split(",")]

df["amenities_list"] = df["amenities"].apply(parse_amenities)

# Amenity count feature
df["amenity_count"] = df["amenities_list"].apply(len)

# Find the most common amenities across the whole dataset
all_amenities = [a for row in df["amenities_list"] for a in row]
amenity_counts = Counter(all_amenities)

print("Top 20 most common amenities:")
for amenity, count in amenity_counts.most_common(20):
    print(f"{amenity}: {count}")

print()
print("Amenity count stats:")
print(df["amenity_count"].describe())

# Flag features for premium/distinguishing amenities
premium_amenities = [
    "Water Front",
    "Smart Home",
    "Private Garage",
    "Bar/Lounge",
    "Fingerprint Access",
    "Health club with Steam / Jaccuzi",
    "Theme based Architectures",
]

for amenity in premium_amenities:
    col_name = "has_" + amenity.lower().replace(" ", "_").replace("/", "_")
    df[col_name] = df["amenities_list"].apply(lambda x: 1 if amenity in x else 0)

flag_cols = [c for c in df.columns if c.startswith("has_")]
print("Flag columns created:", flag_cols)
print()
print(df[flag_cols].sum())

# Drop the intermediate list column (not needed downstream, can't be used directly by models)
df = df.drop(columns=["amenities_list"])

df.to_csv("data/processed/featured.csv", index=False)
print("Saved:", df.shape)
print("New columns:", df.columns.tolist())