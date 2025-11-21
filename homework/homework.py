# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando PCA. El PCA usa todas las componentes.
# - Estandariza la matriz de entrada.
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una maquina de vectores de soporte (svm).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#
# %% [markdown]
# # 1. Importación de librerías y configuración

# %%
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
import zipfile
import pickle
import gzip
import json
import os
import pandas as pd


# %% [markdown]
# # 2. Limpieza y preparación de datos

# %%
def limpiar_datos(datos: pd.DataFrame) -> pd.DataFrame:
    datos = datos.copy()
    datos = datos.drop("ID", axis=1)
    datos = datos.rename(columns={"default payment next month": "default"})
    datos = datos.dropna()
    datos = datos[(datos["EDUCATION"] != 0) & (datos["MARRIAGE"] != 0)]
    datos.loc[datos["EDUCATION"] > 4, "EDUCATION"] = 4
    return datos


def cargar_dataset_desde_zip(zip_path: str, inner_csv: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(inner_csv) as f:
            return pd.read_csv(f)


# %% [markdown]
# # 3. Definición del pipeline SVM + PCA + selección de características

# %%
def modelo() -> Pipeline:
    categoricas = ["SEX", "EDUCATION", "MARRIAGE"]
    numericas = [
        "LIMIT_BAL", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
    ]

    preprocesador = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
            ("scaler", StandardScaler(), numericas),
        ],
        remainder="passthrough",
    )

    selector = SelectKBest(score_func=f_classif)

    pipeline = Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("pca", PCA()),
            ("seleccionar_k_mejores", selector),
            ("clasificador", SVC(kernel="rbf", random_state=42)),
        ]
    )
    return pipeline


def hiperparametros(
    modelo: Pipeline,
    n_divisiones: int,
    x_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series,
    puntuacion: str,
) -> GridSearchCV:
    estimador = GridSearchCV(
        estimator=modelo,
        param_grid={
            "pca__n_components": [20, 21],
            "seleccionar_k_mejores__k": [12],
            "clasificador__kernel": ["rbf"],
            "clasificador__gamma": [0.099],
        },
        cv=n_divisiones,
        refit=True,
        verbose=0,
        return_train_score=False,
        scoring=puntuacion,
    )
    estimador.fit(x_entrenamiento, y_entrenamiento)
    return estimador


# %% [markdown]
# # 4. Métricas y matrices de confusión

# %%
def metricas(
    modelo,
    x_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series,
    x_prueba: pd.DataFrame,
    y_prueba: pd.Series,
):
    y_pred_ent = modelo.predict(x_entrenamiento)
    y_pred_test = modelo.predict(x_prueba)

    metricas_entrenamiento = {
        "type": "metrics",
        "dataset": "train",
        "precision": precision_score(y_entrenamiento, y_pred_ent, average="binary"),
        "balanced_accuracy": balanced_accuracy_score(y_entrenamiento, y_pred_ent),
        "recall": recall_score(y_entrenamiento, y_pred_ent, average="binary"),
        "f1_score": f1_score(y_entrenamiento, y_pred_ent, average="binary"),
    }

    metricas_prueba = {
        "type": "metrics",
        "dataset": "test",
        "precision": precision_score(y_prueba, y_pred_test, average="binary"),
        "balanced_accuracy": balanced_accuracy_score(y_prueba, y_pred_test),
        "recall": recall_score(y_prueba, y_pred_test, average="binary"),
        "f1_score": f1_score(y_prueba, y_pred_test, average="binary"),
    }

    return metricas_entrenamiento, metricas_prueba


def matriz(
    modelo,
    x_entrenamiento: pd.DataFrame,
    y_entrenamiento: pd.Series,
    x_prueba: pd.DataFrame,
    y_prueba: pd.Series,
):
    y_pred_ent = modelo.predict(x_entrenamiento)
    y_pred_test = modelo.predict(x_prueba)

    cm_ent = confusion_matrix(y_entrenamiento, y_pred_ent)
    tn_e, fp_e, fn_e, tp_e = cm_ent.ravel()

    cm_test = confusion_matrix(y_prueba, y_pred_test)
    tn_t, fp_t, fn_t, tp_t = cm_test.ravel()

    matriz_entrenamiento = {
        "type": "cm_matrix",
        "dataset": "train",
        "true_0": {
            "predicted_0": int(tn_e),
            "predicted_1": int(fp_e),
        },
        "true_1": {
            "predicted_0": int(fn_e),
            "predicted_1": int(tp_e),
        },
    }

    matriz_prueba = {
        "type": "cm_matrix",
        "dataset": "test",
        "true_0": {
            "predicted_0": int(tn_t),
            "predicted_1": int(fp_t),
        },
        "true_1": {
            "predicted_0": int(fn_t),
            "predicted_1": int(tp_t),
        },
    }

    return matriz_entrenamiento, matriz_prueba


# %% [markdown]
# # 5. Guardado del modelo y de las métricas

# %%
def guardar_modelo(modelo, path: str = "files/models/model.pkl.gz") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(modelo, f)


def guardar_metricas(metricas_lista, path: str = "files/output/metrics.json") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for metrica in metricas_lista:
            f.write(json.dumps(metrica) + "\n")


# %% [markdown]
# # 6. Ejecución completa del flujo

# %%
def main():
    # Paso 1: carga desde ZIP (mismos nombres internos que tu código original)
    datos_prueba = cargar_dataset_desde_zip(
        "files/input/test_data.csv.zip",
        "test_default_of_credit_card_clients.csv",
    )
    datos_entrenamiento = cargar_dataset_desde_zip(
        "files/input/train_data.csv.zip",
        "train_default_of_credit_card_clients.csv",
    )

    # Paso 2: limpieza
    datos_prueba_limpios = limpiar_datos(datos_prueba)
    datos_entrenamiento_limpios = limpiar_datos(datos_entrenamiento)

    # Paso 3: división X / y
    x_entrenamiento = datos_entrenamiento_limpios.drop("default", axis=1)
    y_entrenamiento = datos_entrenamiento_limpios["default"]

    x_prueba = datos_prueba_limpios.drop("default", axis=1)
    y_prueba = datos_prueba_limpios["default"]

    # Paso 4: modelo + búsqueda de hiperparámetros
    pipe = modelo()
    mejor_modelo = hiperparametros(
        pipe,
        n_divisiones=10,
        x_entrenamiento=x_entrenamiento,
        y_entrenamiento=y_entrenamiento,
        puntuacion="balanced_accuracy",
    )

    # Paso 5: guardar modelo
    guardar_modelo(mejor_modelo)

    # Paso 6: métricas
    metricas_entrenamiento, metricas_prueba = metricas(
        mejor_modelo, x_entrenamiento, y_entrenamiento, x_prueba, y_prueba
    )

    matriz_entrenamiento, matriz_prueba = matriz(
        mejor_modelo, x_entrenamiento, y_entrenamiento, x_prueba, y_prueba
    )

    # Paso 7: guardar métricas y matrices
    guardar_metricas(
        [
            metricas_entrenamiento,
            metricas_prueba,
            matriz_entrenamiento,
            matriz_prueba,
        ]
    )


# %%
if __name__ == "__main__":
    main()
