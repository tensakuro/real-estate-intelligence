import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score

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

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42)),
])

print("Setup complete")

# ---------------------------------------------------------
# Grid search for best hyperparameters
# ---------------------------------------------------------
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
}

kfold = KFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=kfold,
    scoring="r2",
    n_jobs=-1,
    verbose=1,
)

mlflow.set_experiment("real-estate-tuning")

with mlflow.start_run(run_name="random_forest_gridsearch"):
    grid_search.fit(X, y)

    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    mlflow.log_params(best_params)
    mlflow.log_metric("best_cv_r2", best_score)

    print("Best params:", best_params)
    print("Best CV R2:", best_score)

best_pipeline = grid_search.best_estimator_

# ---------------------------------------------------------
# Single held-out test check (sanity check, one split)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

best_pipeline.fit(X_train, y_train)
y_pred = best_pipeline.predict(X_test)

test_mae = mean_absolute_error(y_test, y_pred)
test_r2 = r2_score(y_test, y_pred)

print()
print("=== Held-out test set (not used in grid search) ===")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test R2: {test_r2:.4f}")

# ---------------------------------------------------------
# Robustness check across 5 different random splits
# ---------------------------------------------------------
scores = []
for seed in [0, 1, 2, 3, 4]:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    best_pipeline.fit(X_tr, y_tr)
    y_pred = best_pipeline.predict(X_te)
    scores.append(r2_score(y_te, y_pred))

print()
print("Test R2 across 5 different random splits:", [round(s, 3) for s in scores])
print("Mean:", np.mean(scores).round(3), " Std:", np.std(scores).round(3))

# ---------------------------------------------------------
# Refit on FULL dataset for the final deployable model
# ---------------------------------------------------------
best_pipeline.fit(X, y)

with mlflow.start_run(run_name="random_forest_final_validated"):
    mlflow.log_params(best_params)
    mlflow.log_metric("mean_test_r2_5splits", np.mean(scores))
    mlflow.log_metric("std_test_r2_5splits", np.std(scores))
    mlflow.log_metric("cv_r2_gridsearch", best_score)

    # mlflow.sklearn.log_model(best_pipeline, "model")
    mlflow.sklearn.log_model(best_pipeline, "model", serialization_format="pickle")

print()
print("Logged final validated model to MLflow (trained on full dataset)")

