"""
Higienización estructural y extracción de conjuntos de datos por tarea.

Las operaciones de este módulo son deterministas fila a fila y no dependen de
estadísticos muestrales; por tanto pueden aplicarse antes de la partición
Train/Test sin introducir fuga de información.
"""

import pandas as pd

BASE_NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
BASE_CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]
DERIVED_FEATURES = ["income_to_loan_ratio", "emp_to_age_ratio"]
TARGETS = {
    "classification_default": "loan_status",
    "classification_grade": "loan_grade",
    "regression_rate": "loan_int_rate",
}
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]


def load_and_clean_structure(filepath):
    """
    Carga el CSV y aplica higienización estructural determinista.

    Reglas: eliminación de duplicados exactos y de registros físicamente
    inconsistentes (edad > 100 años o antigüedad laboral superior a la edad).
    Los nulos de ``person_emp_length`` se conservan para su imputación dentro
    del pipeline de cada pliegue.

    Returns
    -------
    df_clean : pandas.DataFrame
    audit_report : pandas.DataFrame
        Filas eliminadas por regla y tamaño resultante.
    """
    df = pd.read_csv(filepath)
    n0 = len(df)
    steps = [("Registros originales", 0, n0)]

    df = df.drop_duplicates()
    steps.append(("Duplicados exactos", n0 - len(df), len(df)))

    n = len(df)
    df = df[~(df["person_age"] > 100)]
    steps.append(("person_age > 100", n - len(df), len(df)))

    n = len(df)
    # La comparación con NaN es False: los nulos legítimos se conservan.
    df = df[~(df["person_emp_length"] > df["person_age"])]
    steps.append(("person_emp_length > person_age", n - len(df), len(df)))

    audit_report = pd.DataFrame(steps, columns=["regla", "filas_eliminadas", "filas_resultantes"])
    return df.reset_index(drop=True), audit_report


def stratification_key(df_clean, min_count=10):
    """
    Clave de estratificación conjunta ``loan_status × loan_grade`` para una partición
    maestra Train/Test común a los tres problemas (ninguna fila de Test de una tarea
    aparece en el Train de otra). Las combinaciones con menos de ``min_count`` filas
    se fusionan con la combinación mayoritaria de su mismo grado.
    """
    key = df_clean["loan_status"].astype(str) + "_" + df_clean["loan_grade"]
    counts = key.value_counts()
    for rare in counts[counts < min_count].index:
        grade = rare.split("_")[1]
        majority = key[df_clean["loan_grade"] == grade].value_counts().index[0]
        key = key.replace(rare, majority)
    return key


def get_task_dataset(df_clean, task):
    """
    Devuelve ``(X, y)`` con los 9 predictores de originación y la etiqueta de la tarea.

    Las dos etiquetas no correspondientes se excluyen siempre de ``X``. Para
    ``task="regression_rate"`` se descartan las filas con tasa nula (el objetivo
    nunca se imputa).
    """
    if task not in TARGETS:
        raise ValueError(f"Tarea desconocida: {task}. Opciones: {list(TARGETS)}")
    target = TARGETS[task]
    df = df_clean
    if task == "regression_rate":
        df = df[df[target].notna()]
    X = df[BASE_NUMERIC_FEATURES + BASE_CATEGORICAL_FEATURES].reset_index(drop=True)
    y = df[target].reset_index(drop=True)
    return X, y
