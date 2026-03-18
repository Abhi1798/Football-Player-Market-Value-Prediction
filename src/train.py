import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
import joblib

from src.data_preprocessing import load_data, prepare_features_and_target

def train_model(data_path: str) -> None:
    df = load_data(data_path)
    X, y = prepare_features_and_target(df)

    y_log = np.log1p(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=42
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred_log = model.predict(X_test)

    y_pred = np.expm1(y_pred_log)
    y_test_actual = np.expm1(y_test)

    rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
    mae = mean_absolute_error(y_test_actual, y_pred)
    r2 = r2_score(y_test_actual, y_pred)

    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"R2: {r2:.4f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/xgb_model.pkl")
    print("Model saved to models/xgb_model.pkl")

    joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")
    print("Feature columns saved to models/feature_columns.pkl")

if __name__ == "__main__":
    train_model("/Users/AB_17/Desktop/football-valuation-ml/data/raw/player_stats.csv")