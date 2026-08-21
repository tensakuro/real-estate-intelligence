import pandas as pd
import re

df = pd.read_csv("data/raw/banglore3final.csv")

def extract_bedrooms(text):
    if pd.isna(text):
        return None

    match = re.search(r'(\d+)\s*BHK', str(text),flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None

df["bedrooms_extracted"]=df["auto_des"].apply(extract_bedrooms)

bedrooms_found=df["bedrooms_extracted"].notnull().sum()

total_rows=len(df)
bedroom_recovery_rate=bedrooms_found/total_rows*100

print(f"Percentage of rows with bedrooms extracted: {bedroom_recovery_rate:.1f}%")

print("\nBedroom distribution:")
print(
    df["bedrooms_extracted"]
    .value_counts()
    .sort_index()
)


def extract_property_type(text):
    if pd.isna(text):
        return None
    match = re.search(r"BHK,\s*([A-Za-z\s]+?)\s+is available", text)
    if match:
        return match.group(1).strip()
    return None

df["property_type_extracted"] = df["auto_des"].apply(extract_property_type)

print()
print("Property type recovered:", df["property_type_extracted"].notna().sum(), "/", len(df))
print(df["property_type_extracted"].value_counts())

# covAreaUnit looks like area in sqft — rename it clearly
df["area_sqft"] = df["covAreaUnit"]

print()
print("Area recovered:", df["area_sqft"].notna().sum(), "/", len(df))
print(df["area_sqft"].describe())


has_area = df["area_sqft"].notna()
has_coords = df["lat"].notna() & df["lon"].notna()
has_both = has_area & has_coords

print()
print("Rows with area only:", has_area.sum())
print("Rows with coords only:", has_coords.sum())
print("Rows with BOTH area and coords:", has_both.sum())
print("Rows with EITHER:", (has_area | has_coords).sum())

def clean_dataset(df):
    # Keep only rows with both coordinates and area (our core usable subset)
    mask = df["lat"].notna() & df["lon"].notna() & df["area_sqft"].notna()
    clean_df = df[mask].copy()

    # Remove area outliers using IQR method
    q1 = clean_df["area_sqft"].quantile(0.25)
    q3 = clean_df["area_sqft"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    clean_df = clean_df[clean_df["area_sqft"] <= upper_bound]

    # Remove price outliers the same way
    q1_price = clean_df["actualprice"].quantile(0.25)
    q3_price = clean_df["actualprice"].quantile(0.75)
    iqr_price = q3_price - q1_price
    upper_price = q3_price + 1.5 * iqr_price
    clean_df = clean_df[clean_df["actualprice"] <= upper_price]

    return clean_df


cleaned = clean_dataset(df)
print()
print("Final cleaned shape:", cleaned.shape)
print("Area stats after cleaning:")
print(cleaned["area_sqft"].describe())
print()
print("Price stats after cleaning:")
print(cleaned["actualprice"].describe())

final_columns = [
    "actualprice",
    "bedrooms_extracted",
    "property_type_extracted",
    "area_sqft",
    "lat",
    "lon",
    "locality",
    "city",
    "parking",
    "amenities",
    "seller_type",
    "tenantsPreference",
]

final_df = cleaned[final_columns].copy()

final_df = final_df.rename(columns={
    "bedrooms_extracted": "bedrooms",
    "property_type_extracted": "property_type",
    "actualprice": "price",
})

print()
print("Final columns:", final_df.columns.tolist())
print("Missing values in final dataset:")
print(final_df.isnull().sum())

final_df.to_csv("data/processed/cleaned.csv", index=False)
print()
print("Saved to data/processed/cleaned.csv")