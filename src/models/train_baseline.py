import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, KFold
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as xgb
import mlflow

df = pd.read_csv("data/processed/featured.csv")

# Features and target
# numeric_features = ["bedrooms", "area_sqft", "distance_to_metro",
#                      "distance_to_hospital", "distance_to_school", "neighborhood_price"]

numeric_features = ["bedrooms", "area_sqft", "distance_to_metro",
                     "distance_to_hospital", "distance_to_school",
                     "neighborhood_price", "amenity_count",
                     "has_water_front", "has_smart_home", "has_private_garage",
                     "has_bar_lounge", "has_fingerprint_access",
                     "has_health_club_with_steam___jaccuzi", "has_theme_based_architectures"]
categorical_features = ["property_type", "seller_type"]

print("Missing values per column:")
print(df[numeric_features + categorical_features].isnull().sum())

X = df[numeric_features + categorical_features]
y = np.log1p(df["price"])  # log-transform target, per our EDA finding

print("X shape:", X.shape)
print("y shape:", y.shape)

# Preprocessor WITH imputers to handle the 3 missing rows
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
        ("cat", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ]
)

print("Preprocessor created")

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.01),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=200, random_state=42),
}

print("Models defined:", list(models.keys()))

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

results = []

mlflow.set_experiment("real-estate-baseline-models")

for name, model in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model),
    ])

    cv_results = cross_validate(
        pipeline, X, y,
        cv=kfold,
        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    )

    mae = -cv_results["test_neg_mean_absolute_error"].mean()
    rmse = -cv_results["test_neg_root_mean_squared_error"].mean()
    r2 = cv_results["test_r2"].mean()

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", name)
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_metric("cv_mae", mae)
        mlflow.log_metric("cv_rmse", rmse)
        mlflow.log_metric("cv_r2", r2)

    results.append({"Model": name, "CV MAE": mae, "CV RMSE": rmse, "R2": r2})
    print(f"{name}: MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print()
print("=== Final Comparison ===")
print(results_df.to_string(index=False))

# Convert the winning model's MAE back to actual rupees for interpretability
best_model_name = results_df.iloc[0]["Model"]
best_mae_log = results_df.iloc[0]["CV MAE"]

# Approximate real-world MAE by comparing typical price to its log
sample_price = df["price"].median()
approx_pct_error = (np.expm1(np.log1p(sample_price) + best_mae_log) - sample_price) / sample_price

print(f"\nBest model: {best_model_name}")
print(f"At median price (₹{sample_price:,.0f}), MAE of {best_mae_log:.3f} in log-space ≈ {approx_pct_error*100:.1f}% typical error")