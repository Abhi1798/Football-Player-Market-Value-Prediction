# ⚽ Football Player Market Value Prediction

## Project Overview

This project builds an end-to-end machine learning pipeline to predict football player market values using structured player attributes. The goal is to simulate a real-world data science workflow, from raw data processing to model deployment, while emphasizing model comparison, interpretability, and production readiness.

---

## Problem Statement

Accurately estimating a football player’s market value is crucial for clubs, scouts, and analysts. This project aims to:

* Predict player market value based on structured features
* Compare multiple regression models
* Identify key factors driving player valuation

---

## Dataset

* Source: FIFA 24 Player Stats (Kaggle)
* Size: ~5,600 players, 40+ features
* Features include:

  * Player attributes (ball control, dribbling, passing, etc.)
  * Physical traits (height, weight, age)
  * Goalkeeping attributes
  * Nationality (country)

> ⚠️ Note: The dataset is based on FIFA ratings, which may implicitly encode player value.

---

## Approach

### 1. Data Preprocessing

* Cleaned currency-formatted target (`value`)
* Removed non-informative columns (`player`, `club`)
* Handled missing values (dropped `marking`)
* One-hot encoded categorical variables (`country`)

### 2. Feature Engineering

* Basic transformation of features
* Log transformation applied to target variable to handle skewness

### 3. Model Development

Trained and compared:

* Linear Regression
* Random Forest Regressor
* XGBoost Regressor

---

## 📈 Results

| Model             | RMSE      | MAE       | R²       |
| ----------------- | --------- | --------- | -------- |
| Linear Regression | ~6.6M     | ~3.1M     | 0.25     |
| Log Linear        | ~6.6M     | ~1.28M    | 0.25     |
| Random Forest     | 2.37M     | 0.63M     | 0.91     |
| ✅ XGBoost (Best)  | **1.87M** | **0.53M** | **0.94** |

---

## 🔍 Key Insights

* **Reactions** is the most influential feature (~37% importance)
* Technical attributes (ball control, passing, dribbling) dominate valuation
* Age plays a role but is not the primary driver
* Model performs strongly overall but:

  * Underestimates high-value players
  * Shows heteroscedastic behavior (error increases with value)

---

## Model Evaluation

### Observations:

* Strong performance for average players
* Reduced accuracy for extreme high-value players
* Tree-based models outperform linear models significantly

---

## Limitations

* Dataset uses FIFA ratings → not true market dynamics
* Possible implicit leakage (ratings correlate with value)
* No real-world factors:

  * Contracts
  * Injuries
  * Club reputation
  * League strength

---

## Future Improvements

* Use Transfermarkt dataset for real market values
* Combine FIFA attributes with real-world data
* Add engineered features (e.g., performance indices)
* Hyperparameter tuning (GridSearch / Optuna)
* Add SHAP explainability
* Deploy on cloud (AWS / Render)

---

## Project Structure

```
football-valuation-ml/
├── data/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   ├── predict.py
├── models/
├── api/
├── README.md
```

---

## How to Run

### 1. Train model

```bash
python3 -m src.train
```

### 2. Run prediction script

```bash
python3 -m src.predict
```

### 3. Start API

```bash
uvicorn api.app:app --reload
```

### 4. Access API docs

```
http://127.0.0.1:8000/docs
```

---

## 🔌 API Endpoint

### POST `/predict`

**Input:**

```json
{
  "age": 24,
  "reactions": 85,
  "ball_control": 82
}
```

**Output:**

```json
{
  "predicted_value": 39806936.0
}
```

---

## Key Takeaway

This project demonstrates:

* End-to-end ML pipeline design
* Model comparison and evaluation
* Feature importance analysis
* Production-oriented thinking (modular code + API)

---

## Author

Abhishek Yadav
