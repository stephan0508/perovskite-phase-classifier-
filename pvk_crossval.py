# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 19:09:23 2026

@author: ADMIN
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


df=pd.read_csv("C:/Users/ADMIN/Documents/PVK/Crystal_structure.csv")

# 1. Definimos explícitamente la lista de características numéricas físicas (excluyendo texto)
features = [
    "v(A)",
    "v(B)",
    "r(AXII)(Å)",
    "r(AVI)(Å)",
    "r(BVI)(Å)",
    "EN(A)",
    "EN(B)",
    "l(A-O)(Å)",
    "l(B-O)(Å)",
    "ΔENR",
    "tG",
    "μ",
]

# como ejercicio verificar si es necesaria el uso de replace cuando ya se utiliza error=coerce

df["v(A)"] = df["v(A)"].replace('-', np.nan)
df['v(A)'] = pd.to_numeric(df['v(A)'], errors='coerce')

df["v(B)"] = df["v(B)"].replace('-', np.nan)
df['v(B)'] = pd.to_numeric(df['v(B)'], errors='coerce')

df["τ"] = df["τ"].replace('-', np.nan)
df['τ'] = pd.to_numeric(df['τ'], errors='coerce')


target_column = "Lowest distortion"

# CORRECCIÓN 1: Eliminar filas donde la variable objetivo sea un guión '-' o nula
df = df[df[target_column] != "-"]
df = df.dropna(subset=[target_column])


X = df[features].copy()
y = df[target_column]

n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

print(skf)
print(type(skf))

# Instanciar el clasificador con manejo de clases desbalanceadas nativo
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    class_weight='balanced',  # Clave para penalizar errores en fases minoritarias
    random_state=42,
    n_jobs=-1
)

# Listas para almacenar métricas por cada fold
macro_f1_scores = []
all_y_true = []
all_y_pred = []


print(f"--- Iniciando validación cruzada estratificada ({n_splits} folds) ---")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    # Separación estricta sin data leakage
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # Entrenamiento del modelo
    model.fit(X_train, y_train)
    
    # Predicción en el conjunto de validación de este fold
    y_pred = model.predict(X_val)
    
    # Calcular Macro F1 para este fold
    from sklearn.metrics import f1_score
    fold_macro_f1 = f1_score(y_val, y_pred, average='macro')
    macro_f1_scores.append(fold_macro_f1) 
    
    # Acumular para el reporte global
    all_y_true.extend(y_val)
    all_y_pred.extend(y_pred)
    
    print(f"Fold {fold + 1} | Macro F1: {fold_macro_f1:.4f}")
    
    
print("\n--- Resultados Globales (Out-of-Fold) ---")
print(f"Macro F1 Promedio: {np.mean(macro_f1_scores):.4f} (± {np.std(macro_f1_scores):.4f})")
print("\nReporte detallado de clasificación:")
print(classification_report(all_y_true, all_y_pred))    

labels = ['cubic', 'orthorhombic', 'rhombohedral', 'tetragonal']

# 1. Matriz de confusión en conteos absolutos
cm = confusion_matrix(all_y_true, all_y_pred, labels=labels)
print("Matriz de confusión (conteos):")
print(cm)

# 2. Matriz normalizada por fila (valores entre 0 y 1 -> porcentaje por clase real)
cm_norm = confusion_matrix(all_y_true, all_y_pred, labels=labels, normalize='true')

# 3. Graficar y guardar en alta resolución para tu repositorio
fig, ax = plt.subplots(figsize=(7, 5.5), dpi=300)
disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=labels)
disp.plot(ax=ax, cmap='Blues', values_format='.2f', colorbar=True)


plt.title('Normalized Confusion Matrix (5-Fold Stratified CV)')
plt.xlabel('Predicted Phase')
plt.ylabel('True Phase')
plt.tight_layout()

# Guarda la imagen en tu carpeta del proyecto (crea una carpeta 'results' o guárdala junto al script)
plt.savefig('confusion_matrix_normalized.png', dpi=300)
plt.show()


























