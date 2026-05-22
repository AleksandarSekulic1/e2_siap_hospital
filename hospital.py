"""Kratka analiza i predikcija ponovnog prijema pacijenata."""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes_data" / "diabetic_data.csv"
PLOT_PATH = BASE_DIR / "analiza_rezultati.png"

FEATURE_NAMES = {
    "age": "Starosna grupa",
    "race": "Rasa",
    "gender": "Pol",
    "admission_type_id": "Tip prijema",
    "discharge_disposition_id": "Tip otpusta",
    "admission_source_id": "Izvor prijema",
    "time_in_hospital": "Duzina boravka",
    "num_lab_procedures": "Broj laboratorijskih analiza",
    "num_procedures": "Broj procedura",
    "num_medications": "Broj lekova",
    "number_outpatient": "Ambulantni pregledi",
    "number_emergency": "Hitni prijemi",
    "number_inpatient": "Ranije hospitalizacije",
    "number_diagnoses": "Broj dijagnoza",
    "medical_specialty": "Specijalnost lekara",
    "payer_code": "Sifra osiguranja",
    "max_glu_serum": "Glukoza u serumu",
    "A1Cresult": "HbA1c rezultat",
    "change": "Promena terapije",
    "diabetesMed": "Lekovi za dijabetes",
    "insulin": "Insulin",
    "diag_1": "Prva dijagnoza",
    "diag_2": "Druga dijagnoza",
    "diag_3": "Treca dijagnoza",
    "total_prev_visits": "Ukupno prethodnih poseta",
    "meds_per_day": "Lekova po danu",
    "had_prior_visits": "Imao ranije posete",
}


def pretty_name(name: str) -> str:
    return FEATURE_NAMES.get(name, name.replace("_", " ").replace("-", " "))


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["readmitted_binary"] = (df["readmitted"] != "NO").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_prev_visits"] = df[["number_outpatient", "number_emergency", "number_inpatient"]].sum(axis=1)
    df["had_prior_visits"] = (df["total_prev_visits"] > 0).astype(int)
    df["meds_per_day"] = df["num_medications"] / (df["time_in_hospital"] + 1)
    return df


def data_quality_report(df: pd.DataFrame) -> None:
    checked = add_features(df)
    numeric = checked.select_dtypes(include=[np.number]).drop(columns=["readmitted_binary"], errors="ignore")
    corr = numeric.corr(numeric_only=True).abs().where(np.triu(np.ones(numeric.shape[1]), k=1).astype(bool))
    high_corr = corr.stack().sort_values(ascending=False).head(5)

    print(f"Dataset: {len(df):,} redova, {df.shape[1]} kolona")
    print(f"Duplikati: {df.duplicated().sum()}")
    print("Najvise nedostaju: " + ", ".join(
        f"{pretty_name(col)}={count}" for col, count in df.isna().sum().sort_values(ascending=False).head(2).items() if count > 0
    ))
    target = df['readmitted'].value_counts()
    print(f"Klase: NO={target.get('NO', 0)}, >30={target.get('>30', 0)}, <30={target.get('<30', 0)}")
    print(f"Ponovni prijem: {(df['readmitted'] != 'NO').mean() * 100:.2f}%")
    print(f"Najcesca klasa daje baznu tacnost: {target.max() / len(df) * 100:.2f}%")
    print("Najjace korelacije medju numerickim kolonama:")
    any_found = False
    for (left, right), value in high_corr.items():
        if value >= 0.85:
            any_found = True
            print(f"- {pretty_name(left)} / {pretty_name(right)}: {value:.2f}")
    if not any_found:
        print("- nema veoma jakih korelacija iznad 0.85")


def prepare_data(df: pd.DataFrame):
    df = add_features(df)
    drop_cols = ["encounter_id", "patient_nbr", "readmitted", "readmitted_binary", "number_outpatient", "number_emergency", "number_inpatient"]
    if "weight" in df.columns:
        drop_cols.append("weight")

    X = df.drop(columns=drop_cols).copy()
    y = df["readmitted_binary"].copy()

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    for col in cat_cols:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    return X, y, X_train, X_test, y_train, y_test


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression Balanced": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, proba),
            "pred": pred,
            "proba": proba,
        }
    return results


def plot_results(df, results, y_test):
    best_name = max(results, key=lambda k: results[k]["f1"])
    best = results[best_name]
    feature_importance = pd.DataFrame(
        {
            "Feature": results["Random Forest"]["model"].feature_names_in_,
            "Label": [pretty_name(col) for col in results["Random Forest"]["model"].feature_names_in_],
            "Importance": results["Random Forest"]["model"].feature_importances_,
        }
    ).sort_values("Importance", ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    target_counts = df["readmitted"].value_counts()
    axes[0, 0].bar(target_counts.index, target_counts.values, color=["#2ecc71", "#e74c3c", "#3498db"])
    axes[0, 0].set_title("Ponovni prijem")
    axes[0, 0].set_ylabel("Broj pacijenata")

    cm = confusion_matrix(y_test, best["pred"])
    sns = __import__("seaborn")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 1], xticklabels=["Ne", "Da"], yticklabels=["Ne", "Da"])
    axes[0, 1].set_title(f"Matrica zabune - {best_name}")
    axes[0, 1].set_xlabel("Predikcija")
    axes[0, 1].set_ylabel("Stvarno")

    for name, result in results.items():
        fpr, tpr, _ = roc_curve(y_test, result["proba"])
        axes[1, 0].plot(fpr, tpr, label=f"{name} ({result['roc_auc']:.3f})")
    axes[1, 0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1, 0].set_title("ROC krive")
    axes[1, 0].set_xlabel("False Positive Rate")
    axes[1, 0].set_ylabel("True Positive Rate")
    axes[1, 0].legend(fontsize=8)

    top = feature_importance.head(10)
    axes[1, 1].barh(top["Label"][::-1], top["Importance"][::-1], color="steelblue")
    axes[1, 1].set_title("Najvaznije karakteristike")

    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=300, bbox_inches="tight")
    plt.show()

    return best_name, feature_importance


def print_summary(df, X, y, results, best_name, feature_importance):
    best = results[best_name]
    print("=" * 72)
    print("ANALIZA I PREDIKCIJA PONOVNOG PRIJEMA PACIJENATA")
    print("=" * 72)
    print(f"Pacijenti: {len(df):,}")
    print(f"Karakteristike: {len(X.columns)}")
    print(f"Ponovni prijem: {y.mean() * 100:.2f}%")
    print(f"Najbolji model: {best_name}")
    print(f"Tacnost: {best['accuracy']:.4f} | Preciznost: {best['precision']:.4f} | Recall: {best['recall']:.4f} | F1: {best['f1']:.4f} | ROC-AUC: {best['roc_auc']:.4f}")
    print("\nTri najvaznije karakteristike:")
    for _, row in feature_importance.head(3).iterrows():
        print(f"- {row['Label']}: {row['Importance']:.4f}")
    print(f"\nGrafik sacuvan u: {PLOT_PATH.name}")
    print("=" * 72)


def main():
    df = load_data()
    print("Cilj: predikcija da li ce pacijent biti ponovo primljen")
    print("Cilj 3: analiza strukture, ciscenje, feature engineering, neuravnotezenost i osnovni modeli")
    data_quality_report(df)

    X, y, X_train, X_test, y_train, y_test = prepare_data(df)
    print(f"Train/Test: {len(X_train):,}/{len(X_test):,}")

    results = train_models(X_train, X_test, y_train, y_test)
    best_name = max(results, key=lambda k: results[k]["f1"])

    print("\nRezultati modela:")
    for name, r in results.items():
        print(f"- {name}: acc={r['accuracy']:.4f}, f1={r['f1']:.4f}, roc_auc={r['roc_auc']:.4f}")

    best_name, feature_importance = plot_results(df, results, y_test)
    print_summary(df, X, y, results, best_name, feature_importance)


if __name__ == "__main__":
    main()
