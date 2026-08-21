import pandas as pd

df = pd.read_csv("data/raw/banglore3final.csv")


# print(df.info())

print("shape",df.shape)
print()

print("missing percent for each column:")
missing =(df.isnull().mean()*100).round(1).sort_values(ascending=False)

print(missing.to_string())
print()

print("dtypes for each column:")
print(df.dtypes.to_string())
print()

has_coords=df["lat"].notnull() & df["lon"].notnull()
# print("rows with coordinates:",has_coords.sum())
rows_with_coords=has_coords.sum()
total_rows=len(df)
coords_percent = (rows_with_coords/total_rows)*100
print(f"Percentage of rows with coordinates: {coords_percent:.1f}%")
print()

print("price_stats")

print(df["actualprice"].describe())

print()

print("sample auto describe for each column:")
print(df["auto_des"].head(5).to_string())

print("sample property type")

print(df["property_typ"].dropna().unique()[:16])
print()

print("sample covAreaUnit values:")


print(df["covAreaUnit"].dropna().head(10).to_string())