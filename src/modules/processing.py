"""Data cleaning and feature engineering for WasteWise."""
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = [
    "age", "household_size", "plastic_waste_kg", "paper_waste_kg",
    "food_waste_kg", "recycling_frequency", "waste_segregation",
    "reusable_products", "composting", "awareness_score",
    "recycling_score", "habit_category"
]

def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, clean, and engineer features for ML."""
    data = df.copy()

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = data.drop_duplicates().reset_index(drop=True)

    numeric_cols = [
        "age", "household_size", "plastic_waste_kg", "paper_waste_kg",
        "food_waste_kg", "recycling_frequency", "waste_segregation",
        "reusable_products", "composting", "awareness_score",
        "recycling_score"
    ]
    for col in numeric_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Fill numeric missing values with median.
    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())

    # Enforce sensible ranges.
    data["age"] = data["age"].clip(18, 100).round().astype(int)
    data["household_size"] = data["household_size"].clip(1, 20).round().astype(int)
    for col in ["plastic_waste_kg", "paper_waste_kg", "food_waste_kg"]:
        data[col] = data[col].clip(lower=0)
    data["recycling_frequency"] = data["recycling_frequency"].clip(0, 7).round().astype(int)
    for col in ["waste_segregation", "reusable_products", "composting"]:
        data[col] = data[col].clip(0, 1).round().astype(int)
    data["awareness_score"] = data["awareness_score"].clip(1, 10).round().astype(int)
    data["recycling_score"] = data["recycling_score"].clip(0, 100).round().astype(int)

    # Remove rows with invalid target labels, if any.
    valid_labels = {"Eco-Friendly", "Moderate", "Needs Improvement"}
    data = data[data["habit_category"].isin(valid_labels)].copy()

    # Feature engineering.
    data["total_waste_kg"] = (
        data["plastic_waste_kg"]
        + data["paper_waste_kg"]
        + data["food_waste_kg"]
    ).round(2)
    data["recycling_rate"] = (data["recycling_frequency"] / 7).round(3)

    # Consistent column order.
    ordered = [
        "age", "household_size", "plastic_waste_kg", "paper_waste_kg",
        "food_waste_kg", "total_waste_kg", "recycling_frequency",
        "recycling_rate", "waste_segregation", "reusable_products",
        "composting", "awareness_score", "recycling_score",
        "habit_category"
    ]
    return data[ordered]

if __name__ == "__main__":
    raw_path = Path("data/raw/waste_habits_raw.csv")
    output_path = Path("data/processed/waste_habits_processed.csv")
    df = pd.read_csv(raw_path)
    processed = clean_and_engineer(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    print(f"Saved {len(processed)} rows to {output_path}")
