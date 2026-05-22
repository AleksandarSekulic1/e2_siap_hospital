"""
Analiza i predikcija ponovnog prijema pacijenata u bolnicu
Klasifikacioni problem - predviđanje da li će pacijent biti ponovo primljen (kolona readmitted)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, 
                            accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. UČITAVANJE PODATAKA
# ============================================================================

print("=" * 80)
print("1. UČITAVANJE PODATAKA")
print("=" * 80)

df = pd.read_csv('diabetes_data/diabetic_data.csv')
ids_mapping = pd.read_csv('diabetes_data/IDS_mapping.csv')

print(f"\nOblika dataset-a: {df.shape}")
print(f"Broj pacijenata: {df.shape[0]}")
print(f"Broj karakteristika: {df.shape[1]}")

# Prepravljanje ciljne varijable u binarne vrednosti - PRVO!
# Ako je <30 ili >30 => Ponovno primljen (1), ako je NO => Nije ponovo primljen (0)
df['readmitted_binary'] = (df['readmitted'] != 'NO').astype(int)

# ============================================================================
# 2. OSNOVNE INFORMACIJE O PODACIMA
# ============================================================================

print("\n" + "=" * 80)
print("2. OSNOVNE INFORMACIJE O PODACIMA")
print("=" * 80)

print("\nPrvih 5 redova:")
print(df.head())

print("\nTipovi podataka:")
print(df.dtypes)

print("\nOpšte informacije:")
print(df.info())

# ============================================================================
# 3. ANALIZA CILJNE VARIJABLE (readmitted)
# ============================================================================

print("\n" + "=" * 80)
print("3. ANALIZA CILJNE VARIJABLE - PONOVNI PRIJEM (readmitted)")
print("=" * 80)

print("\nVrednosti u koloni 'readmitted':")
print(df['readmitted'].value_counts())
print(f"\nProcenat ponovnih prijema:")
print(df['readmitted'].value_counts(normalize=True) * 100)

# ============================================================================
# 4. ANALIZA NEDOSTATAKA (MISSING VALUES)
# ============================================================================

print("\n" + "=" * 80)
print("4. ANALIZA NEDOSTATAKA (MISSING VALUES)")
print("=" * 80)

missing_data = pd.DataFrame({
    'Kolona': df.columns,
    'Nedostaje': df.isnull().sum(),
    'Procenat': (df.isnull().sum() / len(df)) * 100
})
missing_data = missing_data[missing_data['Nedostaje'] > 0].sort_values('Procenat', ascending=False)

print("\nKolone sa nedostajućim vrednostima:")
if len(missing_data) > 0:
    print(missing_data)
else:
    print("Nema nedostajućih vrednosti!")

# ============================================================================
# 5. DETALJNIJA ANALIZA CILJNE VARIJABLE
# ============================================================================

print("\n" + "=" * 80)
print("5. DETALJNIJA ANALIZA CILJNE VARIJABLE")
print("=" * 80)

print("\nVrednosti kolone 'readmitted':")
print(df['readmitted'].unique())
print(f"\nBroj unikatnih vrednosti: {df['readmitted'].nunique()}")

# Ako postoje vrednosti '<30', '>30', 'No'
target_dist = df['readmitted'].value_counts()
print(f"\nDistribucija:")
for val, count in target_dist.items():
    print(f"  {val}: {count} ({count/len(df)*100:.2f}%)")

# ============================================================================
# 6. ANALIZA NUMERIČKIH KARAKTERISTIKA
# ============================================================================

print("\n" + "=" * 80)
print("6. ANALIZA NUMERIČKIH KARAKTERISTIKA")
print("=" * 80)

numeric_cols = df.select_dtypes(include=[np.number]).columns
print(f"\nNumeričke kolone: {len(numeric_cols)}")
print("\nDeskriptivna statistika:")
print(df[numeric_cols].describe())

# ============================================================================
# 7. ANALIZA KATEGORIČKIH KARAKTERISTIKA
# ============================================================================

print("\n" + "=" * 80)
print("7. ANALIZA KATEGORIČKIH KARAKTERISTIKA")
print("=" * 80)

categorical_cols = df.select_dtypes(include=['object']).columns
print(f"\nKategoričke kolone: {len(categorical_cols)}")

for col in categorical_cols:
    unique_vals = df[col].nunique()
    print(f"\n{col} - {unique_vals} unikatnih vrednosti:")
    print(df[col].value_counts().head(10))

# ============================================================================
# 8. IDENTIFIKACIJA KARAKTERISTIKA ZA MODELOVANJE
# ============================================================================

print("\n" + "=" * 80)
print("8. IDENTIFIKACIJA KARAKTERISTIKA ZA MODELOVANJE")
print("=" * 80)

# Kolone koje ćemo isključiti iz modelovanja
exclude_cols = ['patient_nbr', 'encounter_id', 'readmitted', 'readmitted_binary']
if 'weight' in df.columns:
    exclude_cols.append('weight')  # Često ima previše nedostataka

feature_cols = [col for col in df.columns if col not in exclude_cols]
print(f"\nKolone za modelovanje ({len(feature_cols)}):")
print(feature_cols)

# ============================================================================
# 9. PRIPREMA PODATAKA ZA MODELOVANJE
# ============================================================================

print("\n" + "=" * 80)
print("9. PRIPREMA PODATAKA ZA MODELOVANJE")
print("=" * 80)

df_model = df.copy()

# Odabir karakteristika
X = df_model[feature_cols].copy()
y = df_model['readmitted_binary'].copy()

print(f"\nOblika X: {X.shape}")
print(f"Oblika y: {y.shape}")

print(f"\nDistribucija ciljne varijable (binarna):")
print(y.value_counts())
print(f"\nOdnos ponavljanja: {(y.sum() / len(y) * 100):.2f}%")

# ============================================================================
# 10. KODIRANJE KATEGORICKIH VARIJABLI
# ============================================================================

print("\n" + "=" * 80)
print("10. KODIRANJE KATEGORICKIH VARIJABLI")
print("=" * 80)

# Identifikacija kategoričkih kolona
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"Kategoricke karakteristike ({len(categorical_features)}): {categorical_features[:10]}...")
print(f"Numericke karakteristike ({len(numeric_features)}): {numeric_features[:10]}...")

# Label encoding za kategoricke varijable
le_dict = {}
X_encoded = X.copy()

for col in categorical_features:
    le = LabelEncoder()
    X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
    le_dict[col] = le
    print(f"Kodirano: {col} ({len(le.classes_)} klasa)")

# ============================================================================
# 11. DELJENJE PODATAKA NA TRAIN I TEST SETOVE
# ============================================================================

print("\n" + "=" * 80)
print("11. DELJENJE PODATAKA NA TRAIN I TEST SETOVE")
print("=" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set: {X_train.shape[0]} uzoraka")
print(f"Test set: {X_test.shape[0]} uzoraka")
print(f"\nProcenat ponavljanja u train setu: {y_train.mean()*100:.2f}%")
print(f"Procenat ponavljanja u test setu: {y_test.mean()*100:.2f}%")

# ============================================================================
# 12. SKALIRANJE NUMERICKIH KARAKTERISTIKA
# ============================================================================

print("\n" + "=" * 80)
print("12. SKALIRANJE NUMERICKIH KARAKTERISTIKA")
print("=" * 80)

scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[numeric_features] = scaler.fit_transform(X_train[numeric_features])
X_test_scaled[numeric_features] = scaler.transform(X_test[numeric_features])

print("Numericke karakteristike su skalirane (StandardScaler)")

# ============================================================================
# 13. TRENIRANJE MODELA
# ============================================================================

print("\n" + "=" * 80)
print("13. TRENIRANJE I EVALUACIJA MODELA")
print("=" * 80)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}

for model_name, model in models.items():
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print('='*60)
    
    # Treniranje
    model.fit(X_train_scaled, y_train)
    
    # Predviđanja
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Evaluacija
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\nAkkuratnost (Accuracy): {accuracy:.4f}")
    print(f"Preciznost (Precision): {precision:.4f}")
    print(f"Osetljivost (Recall): {recall:.4f}")
    print(f"F1 Skor: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    
    print(f"\nMatrica zabune:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")
    
    print(f"\nIzveštaj o klasifikaciji:")
    print(classification_report(y_test, y_pred, 
                               target_names=['Nije ponovo primljen', 'Ponovo primljen']))
    
    results[model_name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }

# ============================================================================
# 14. POREĐENJE MODELA
# ============================================================================

print("\n" + "=" * 80)
print("14. POREĐENJE MODELA")
print("=" * 80)

comparison_df = pd.DataFrame({
    'Model': results.keys(),
    'Accuracy': [results[m]['accuracy'] for m in results.keys()],
    'Precision': [results[m]['precision'] for m in results.keys()],
    'Recall': [results[m]['recall'] for m in results.keys()],
    'F1': [results[m]['f1'] for m in results.keys()],
    'ROC-AUC': [results[m]['roc_auc'] for m in results.keys()]
})

print("\n" + comparison_df.to_string(index=False))

best_model_name = comparison_df.loc[comparison_df['F1'].idxmax(), 'Model']
print(f"\nNajbolji model (po F1 skoru): {best_model_name}")

# ============================================================================
# 15. ANALIZA VAŽNOSTI KARAKTERISTIKA (za Random Forest)
# ============================================================================

print("\n" + "=" * 80)
print("15. ANALIZA VAŽNOSTI KARAKTERISTIKA")
print("=" * 80)

rf_model = results['Random Forest']['model']
feature_importance = pd.DataFrame({
    'Feature': X_encoded.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nTop 20 najvažnijih karakteristika:")
print(feature_importance.head(20).to_string(index=False))

# ============================================================================
# 16. VIZUELIZACIJE
# ============================================================================

print("\n" + "=" * 80)
print("16. KREIRANJE VIZUELIZACIJA")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Distribucija ciljne varijable
ax1 = axes[0, 0]
readmit_counts = df['readmitted'].value_counts()
colors = ['#2ecc71', '#e74c3c']
ax1.bar(readmit_counts.index, readmit_counts.values, color=colors)
ax1.set_title('Distribucija ponovnog prijema', fontsize=12, fontweight='bold')
ax1.set_ylabel('Broj pacijenata')
ax1.set_xlabel('Ponovni prijem')
for i, v in enumerate(readmit_counts.values):
    ax1.text(i, v + 100, str(v), ha='center', fontweight='bold')

# 2. Matrica zabune - Random Forest
ax2 = axes[0, 1]
cm_rf = confusion_matrix(y_test, results['Random Forest']['y_pred'])
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=ax2, 
            xticklabels=['Nije ponovo', 'Ponovo'], 
            yticklabels=['Nije ponovo', 'Ponovo'])
ax2.set_title('Matrica zabune - Random Forest', fontsize=12, fontweight='bold')
ax2.set_ylabel('Stvarna vrednost')
ax2.set_xlabel('Predviđena vrednost')

# 3. ROC krive
ax3 = axes[1, 0]
for model_name in results.keys():
    y_pred_proba = results[model_name]['y_pred_proba']
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = results[model_name]['roc_auc']
    ax3.plot(fpr, tpr, label=f'{model_name} (AUC={auc:.3f})', linewidth=2)

ax3.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
ax3.set_xlabel('Lažna Pozitivna Stopa')
ax3.set_ylabel('Prava Pozitivna Stopa')
ax3.set_title('ROC krive za sve modele', fontsize=12, fontweight='bold')
ax3.legend(loc='lower right')
ax3.grid(True, alpha=0.3)

# 4. Top 15 karakteristika
ax4 = axes[1, 1]
top_features = feature_importance.head(15)
ax4.barh(range(len(top_features)), top_features['Importance'].values, color='steelblue')
ax4.set_yticks(range(len(top_features)))
ax4.set_yticklabels(top_features['Feature'].values)
ax4.set_xlabel('Važnost')
ax4.set_title('Top 15 važnih karakteristika (Random Forest)', fontsize=12, fontweight='bold')
ax4.invert_yaxis()

plt.tight_layout()
plt.savefig('analiza_rezultati.png', dpi=300, bbox_inches='tight')
print("Vizuelizacija sačuvana: analiza_rezultati.png")
plt.show()

# ============================================================================
# 17. ZAKLJUČCI I PREPORUKE
# ============================================================================

print("\n" + "=" * 80)
print("17. ZAKLJUČCI I PREPORUKE")
print("=" * 80)

print(f"""
ANALIZA I PREDIKCIJA PONOVNOG PRIJEMA PACIJENATA

1. KARAKTERISTIKE DATASET-A:
   - Ukupno pacijenata: {len(df):,}
   - Ukupno karakteristika: {len(df.columns)}
   - Procenat ponovnih prijema: {(df_model['readmitted_binary'].sum() / len(df_model) * 100):.2f}%

2. KVALITET PODATAKA:
   - Nedostajuće vrednosti: {missing_data.shape[0] if len(missing_data) > 0 else 'Nema'}
   - Broj kategoričkih karakteristika: {len(categorical_features)}
   - Broj numeričkih karakteristika: {len(numeric_features)}

3. NAJBOLJI MODEL: {best_model_name}
   - Akkuratnost: {results[best_model_name]['accuracy']:.4f}
   - Preciznost: {results[best_model_name]['precision']:.4f}
   - Osetljivost (Recall): {results[best_model_name]['recall']:.4f}
   - F1 Skor: {results[best_model_name]['f1']:.4f}
   - ROC-AUC: {results[best_model_name]['roc_auc']:.4f}

4. TOP 5 NAJVAŽNIJIH KARAKTERISTIKA:
""")

for idx, row in feature_importance.head(5).iterrows():
    print(f"   - {row['Feature']}: {row['Importance']:.4f}")

print(f"""
5. PREPORUKE:
   - Model pokazuje {'dobru' if results[best_model_name]['f1'] > 0.7 else 'prosečnu'} sposobnost predviđanja
   - Fokus na karakteristike sa najvećom važnošću za optimizaciju
   - Razmotriti balansiranje klasa ako postoji neravnoteža
   - Nastavljanje monitoring-a i retraininga modela sa novim podacima
""")

print("\n" + "=" * 80)
print("ANALIZA ZAVRŠENA!")
print("=" * 80)
