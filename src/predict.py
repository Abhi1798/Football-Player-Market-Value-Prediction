import pandas as pd
import numpy as np
import joblib


def load_artifacts():
    model = joblib.load("models/xgb_model.pkl")
    feature_columns = joblib.load("models/feature_columns.pkl")
    return model, feature_columns


def prepare_single_input(player_data: dict, feature_columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame([player_data])

    if "club" in df.columns:
        df = df.drop(columns=["club"])
    if "player" in df.columns:
        df = df.drop(columns=["player"])
    if "marking" in df.columns:
        df = df.drop(columns=["marking"])

    if "country" in df.columns:
        df = pd.get_dummies(df, columns=["country"], drop_first=True)

    df = df.reindex(columns=feature_columns, fill_value=0)
    return df


def predict_player_value(player_data: dict) -> float:
    model, feature_columns = load_artifacts()
    X_input = prepare_single_input(player_data, feature_columns)
    pred_log = model.predict(X_input)[0]
    pred_value = np.expm1(pred_log)
    return float(pred_value)


if __name__ == "__main__":
    sample_player = {
        "country": "England",
        "height": 180,
        "weight": 75,
        "age": 24,
        "ball_control": 82,
        "dribbling": 84,
        "slide_tackle": 55,
        "stand_tackle": 58,
        "aggression": 70,
        "reactions": 85,
        "att_position": 83,
        "interceptions": 50,
        "vision": 80,
        "composure": 84,
        "crossing": 78,
        "short_pass": 81,
        "long_pass": 75,
        "acceleration": 86,
        "stamina": 79,
        "strength": 72,
        "balance": 80,
        "sprint_speed": 85,
        "agility": 84,
        "jumping": 70,
        "heading": 68,
        "shot_power": 79,
        "finishing": 82,
        "long_shots": 76,
        "curve": 74,
        "fk_acc": 68,
        "penalties": 72,
        "volleys": 75,
        "gk_positioning": 10,
        "gk_diving": 12,
        "gk_handling": 11,
        "gk_kicking": 13,
        "gk_reflexes": 10
    }

    prediction = predict_player_value(sample_player)
    print(f"Predicted player value: ${prediction:,.2f}")