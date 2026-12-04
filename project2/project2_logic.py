import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

REQUIRED_COLUMNS = ["Items_Purchased", "Date", "Amount"]

# Formats seen in the raw data. Each is tried explicitly so that
# "2023/4/3" (year first) and "03-04-2023" (day first) are not confused.
DATE_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y"]

# Item_Count, plus calendar features. "Amount" is NOT a feature: the target is
# derived from Amount, so using it as an input would leak the answer.
FEATURES = ["Item_Count", "Day_Of_Week", "Day_Of_Month"]


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse a column of dates written in several formats."""
    text = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        missing = parsed.isna()
        if not missing.any():
            break
        parsed[missing] = pd.to_datetime(text[missing], format=fmt, errors="coerce")
    return parsed


def count_items(value) -> int:
    """Count comma/semicolon separated items, ignoring blanks."""
    if pd.isna(value):
        return 0
    items = str(value).lower().replace(";", ",").split(",")
    return sum(1 for item in items if item.strip())


def _empty_result(message):
    return {"logs": [message], "plots": [None] * 5, "metrics": {}}


def run_project2(df: pd.DataFrame):
    logs = []
    plots = []
    metrics = {}

    # 1. VALIDATION
    if df is None or df.empty:
        return _empty_result("❌ Empty dataset provided")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        return _empty_result(f"❌ Missing required column(s): {', '.join(missing_cols)}")

    df_before = df.copy()

    # 2. BEFORE CLEANING PLOT
    fig_before, ax_before = plt.subplots()
    pd.to_numeric(df_before["Amount"], errors="coerce").plot(kind="hist", bins=20, ax=ax_before)
    ax_before.set_title("Amount Distribution (Before Cleaning)")
    plots.append(fig_before)

    # 3. CLEANING
    df = df.drop_duplicates().copy()

    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Amount"] = df["Amount"].fillna(df["Amount"].median())

    df["Date"] = parse_dates(df["Date"])
    dropped = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    if dropped:
        logs.append(f"ℹ️ Dropped {dropped} rows with a missing or unreadable date")

    df["Items_Purchased"] = df["Items_Purchased"].apply(
        lambda x: "" if pd.isna(x) else ",".join(
            item.strip() for item in str(x).lower().replace(";", ",").split(",") if item.strip()
        )
    )
    df["Item_Count"] = df["Items_Purchased"].apply(count_items)
    df["Day_Of_Week"] = df["Date"].dt.dayofweek
    df["Day_Of_Month"] = df["Date"].dt.day

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Amount"] + FEATURES)

    logs.append(f"✅ Cleaned dataset size: {len(df)} rows")

    # 4. AFTER CLEANING PLOT
    fig_after, ax_after = plt.subplots()
    df["Amount"].plot(kind="hist", bins=20, ax=ax_after)
    ax_after.set_title("Amount Distribution (After Cleaning)")
    plots.append(fig_after)

    # 5. FEATURES & TARGET
    X = df[FEATURES]
    y = (df["Amount"] > df["Amount"].median()).astype(int)

    if y.nunique() < 2 or len(df) < 8:
        logs.append("❌ Not enough varied data to train a classifier")
        while len(plots) < 5:
            plots.append(None)
        return {"logs": logs, "plots": plots, "metrics": metrics, "processed_df": df}

    # 6. TRAIN / TEST SPLIT
    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    # 7. SCALING
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 8. MODEL TRAINING
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
    metrics["baseline_accuracy"] = float(max(y_test.mean(), 1 - y_test.mean()))
    logs.append("✅ Logistic Regression trained successfully")
    logs.append(
        f"📈 Test accuracy: {metrics['accuracy']:.2f} "
        f"(majority-class baseline: {metrics['baseline_accuracy']:.2f})"
    )

    # 9. CONFUSION MATRIX
    fig_cm, ax_cm = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax_cm)
    ax_cm.set_title("Confusion Matrix")
    plots.append(fig_cm)

    # 10. FEATURE IMPORTANCE
    fig_imp, ax_imp = plt.subplots()
    pd.Series(model.coef_[0], index=FEATURES).plot(kind="barh", ax=ax_imp)
    ax_imp.set_title("Feature Importance")
    plots.append(fig_imp)

    # 11. GUI SAFETY (5 PLOTS)
    while len(plots) < 5:
        plots.append(None)

    return {"logs": logs, "plots": plots, "metrics": metrics, "processed_df": df}
