"""
Reentrena el modelo de empleabilidad (Random Forest) sin las variables `*_Desconocido`.

Uso, desde la raíz del repo:
    python -m training.train_employability docs/data_set_extend.xlsx

- Reproduce el preprocesado del notebook con las mismas funciones que usa la API.
- Mantiene hiperparámetros y partición (80/20 estratificada, random_state=42) del modelo original.
- Quita `*_Desconocido` porque la API nunca las activa al servir.
- Sobrescribe trained_models/*.joblib y guarda las métricas (solo agregados) en JSON.

El dataset contiene datos personales y de salud: no debe subirse a git (docs/ lo ignora).
"""

import argparse
import json
import os
import time
from datetime import date

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

from models.employability_model import (
    TRAINED_MODELS_DIR,
    employability_model,
    estandarizar_entrada,
    expected_feature_columns,
    normalizar,
    precalcular_diccionario,
)
from utils.tags import etiquetas

BOOLEANAS = [
    "Coche_Propio",
    "Antecedentes_Penales",
    "Orden_Alejamiento",
    "Incapacidad_Laboral",
    "Minusvalia",
    "Demandante_Empleo",
]
SIMPLES = [
    "Sexo",
    "Edad",
    "Estado_Civil",
    "Pais_Nacimiento",
    "Num_Idiomas",
    "Num_hijos",
    "consiguio_trabajo",
]
# Hiperparámetros elegidos por GridSearchCV en el notebook original.
PARAMS_RF = dict(
    n_estimators=100,
    max_depth=10,
    min_samples_leaf=4,
    min_samples_split=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)


def construir_features(ruta: str) -> tuple[pd.DataFrame, pd.Series]:
    columnas = ["Id_Candidato", *SIMPLES, *BOOLEANAS, *etiquetas]
    raw = pd.read_excel(ruta, usecols=columnas).replace("(NA)", pd.NA)
    df = raw.dropna(subset=["Sexo", "consiguio_trabajo", "Pais_Nacimiento"])

    def minus(col):
        return df[col].astype(str).str.strip().str.lower()

    X = pd.DataFrame(index=df.index)
    X["Edad"] = df["Edad"].astype(float)
    X["Num_Idiomas"] = df["Num_Idiomas"].astype(float).fillna(1)
    X["Is_women"] = minus("Sexo") == "m"
    X["Es_Soltero"] = minus("Estado_Civil") == "soltero"
    X["Hijos"] = (df["Num_hijos"] != 0).fillna(True).astype(bool)
    X["Origen_España"] = minus("Pais_Nacimiento") == "españa"
    for col in BOOLEANAS:
        X[col] = df[col].fillna(False).astype(bool)

    partes = [X]
    for col, labels in etiquetas.items():
        vocabulario = {
            normalizar(item) for fila in df[col].dropna() for item in str(fila).split(",")
        }
        # Orden fijo: los empates de rapidfuzz se resuelven siempre igual.
        diccionario = precalcular_diccionario(sorted(vocabulario), sorted(labels))
        listas = df[col].map(
            lambda t: estandarizar_entrada(None if pd.isna(t) else str(t), diccionario)
        )
        mlb = MultiLabelBinarizer(classes=sorted({*labels, "Desconocido"}))
        one_hot = pd.DataFrame(
            mlb.fit_transform(listas).astype(bool),
            columns=[f"{col}_norm_{c}" for c in mlb.classes_],
            index=df.index,
        )
        desconocido = f"{col}_norm_Desconocido"
        one_hot[desconocido] &= ~one_hot.drop(columns=desconocido).any(axis=1)
        partes.append(one_hot)

    y = minus("consiguio_trabajo") == "sí"
    return pd.concat(partes, axis=1), y


def medir(y, p) -> dict:
    apto = p >= 0.5
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "f1_macro": round(float(f1_score(y, apto, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y, apto)), 4),
        "precision_apto": round(float(precision_score(y, apto, zero_division=0)), 4),
        "recall_apto": round(float(recall_score(y, apto)), 4),
        "pct_apto": round(float(apto.mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reentrena el modelo de empleabilidad.")
    parser.add_argument("dataset", help="Ruta a data_set_extend.xlsx (nunca en git)")
    parser.add_argument("--out", default=TRAINED_MODELS_DIR, help="Carpeta de salida")
    args = parser.parse_args()

    t0 = time.time()
    X, y = construir_features(args.dataset)
    t_prep = time.time() - t0
    print(f"{len(X)} filas, {y.mean():.1%} positivos; preprocesado en {t_prep:.0f} s")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Modelo en uso, tal como se sirve: `*_Desconocido` siempre a False.
    servido = X_test[expected_feature_columns].copy()
    servido[[c for c in servido if c.endswith("_Desconocido")]] = False
    antes = medir(y_test, employability_model.predict_proba(servido)[:, 1])

    features = [c for c in expected_feature_columns if not c.endswith("_Desconocido")]
    t1 = time.time()
    modelo = RandomForestClassifier(**PARAMS_RF).fit(X_train[features], y_train)
    t_fit = time.time() - t1
    modelo.set_params(n_jobs=None)  # al servir se predice una sola fila

    informe = {
        "fecha": date.today().isoformat(),
        "sklearn": sklearn.__version__,
        "filas_train": len(X_train),
        "filas_test": len(X_test),
        "n_features": len(features),
        "params": {k: v for k, v in PARAMS_RF.items() if k != "n_jobs"},
        "segundos": {"preprocesado": round(t_prep, 1), "entrenamiento": round(t_fit, 1)},
        "test_modelo_anterior_servido": antes,
        "train_modelo_nuevo": medir(y_train, modelo.predict_proba(X_train[features])[:, 1]),
        "test_modelo_nuevo": medir(y_test, modelo.predict_proba(X_test[features])[:, 1]),
        "importancias_top10": {
            k: round(float(v), 4)
            for k, v in sorted(
                zip(features, modelo.feature_importances_), key=lambda kv: -kv[1]
            )[:10]
        },
    }
    print(json.dumps(informe, ensure_ascii=False, indent=2))

    if informe["test_modelo_nuevo"]["f1_macro"] <= antes["f1_macro"]:
        raise SystemExit("El modelo nuevo no mejora al que está en uso: no se guarda nada.")

    os.makedirs(args.out, exist_ok=True)
    for nombre, objeto in (("model", modelo), ("features", features)):
        destino = os.path.join(args.out, f"empleabilidad_{nombre}.joblib")
        joblib.dump(objeto, destino + ".tmp", compress=3)
        os.replace(destino + ".tmp", destino)
    with open(os.path.join(args.out, "empleabilidad_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(informe, f, ensure_ascii=False, indent=2)
    print(f"Modelo guardado en {args.out}")


if __name__ == "__main__":
    main()
