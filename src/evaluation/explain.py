import pandas as pd
import numpy as np
import mlflow
import shap
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/featured.csv")

numeric_features = ["bedrooms", "area_sqft", "distance_to_metro",
                     "distance_to_hospital", "distance_to_school",
                     "neighborhood_price", "amenity_count",
                     "has_water_front", "has_smart_home", "has_private_garage",
                     "has_bar_lounge", "has_fingerprint_access",
                     "has_health_club_with_steam___jaccuzi", "has_theme_based_architectures"]
categorical_features = ["property_type", "seller_type"]

X = df[numeric_features + categorical_features]
y = np.log1p(df["price"])

# Load our tuned model back from MLflow instead of retraining
model_uri = "runs:/f53a8f25bf114c1fba58ecd5a9bba433/model"
pipeline = mlflow.sklearn.load_model(model_uri)

print("Model loaded")

# Get the preprocessed feature matrix (SHAP needs numeric data, post-preprocessing)
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

X_transformed = preprocessor.transform(X)
feature_names = preprocessor.get_feature_names_out()

# Build the SHAP explainer for tree-based models (fast, exact)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_transformed)

print("SHAP values computed, shape:", shap_values.shape)

# ---------------------------------------------------------
# Global feature importance
# ---------------------------------------------------------
mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

print("Top 10 most important features:")
print(importance_df.head(10).to_string(index=False))

fig, ax = plt.subplots(figsize=(9, 6))
top_features = importance_df.head(15)
ax.barh(top_features["feature"], top_features["mean_abs_shap"], color="steelblue")
ax.set_xlabel("Mean |SHAP value| (impact on log-price)")
ax.set_title("Global Feature Importance (SHAP)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("notebooks/shap_global_importance.png", dpi=150)
plt.close()

# ---------------------------------------------------------
# Single property explanation
# ---------------------------------------------------------
idx = 0

sample_shap = shap_values[idx]

explanation_df = pd.DataFrame({
    "feature": feature_names,
    "shap_value": sample_shap
}).sort_values("shap_value", key=abs, ascending=False)

base_value_log = explainer.expected_value
if isinstance(base_value_log, np.ndarray):
    base_value_log = base_value_log.item()

predicted_log = base_value_log + sample_shap.sum()

actual_price = df.iloc[idx]["price"]
predicted_price = np.expm1(predicted_log)
base_price = np.expm1(base_value_log)

print(f"Property: {df.iloc[idx]['locality']}, {df.iloc[idx]['bedrooms']:.0f} BHK, {df.iloc[idx]['area_sqft']:.0f} sqft")
print(f"Actual price: ₹{actual_price:,.0f}")
print(f"Predicted price: ₹{predicted_price:,.0f}")
print(f"Base price (average property): ₹{base_price:,.0f}")
print()
print("Top contributors (in log-price impact):")
print(explanation_df.head(10).to_string(index=False))

# ---------------------------------------------------------
# Formatted rupee explanation
# ---------------------------------------------------------
print()
print("=== Formatted Explanation (₹) ===")
print(f"Base price (typical property): ₹{base_price:,.0f}")
print()

cumulative_log = base_value_log
for _, row in explanation_df.head(8).iterrows():
    price_before = np.expm1(cumulative_log)
    cumulative_log += row["shap_value"]
    price_after = np.expm1(cumulative_log)
    delta = price_after - price_before
    sign = "+" if delta >= 0 else "-"
    clean_name = row["feature"].replace("num__", "").replace("cat__", "")
    print(f"{sign} {clean_name}: {sign}₹{abs(delta):,.0f}")

print()
print(f"Final predicted price: ₹{predicted_price:,.0f}")