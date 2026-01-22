import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


def load_and_preprocess(path):
    df = pd.read_csv(path)

    X = df.drop("performance", axis=1)
    y = df["performance"]

    le = LabelEncoder()
    y = le.fit_transform(y)

    num_features = [
        "temperature_K", "pressure_bar", "time_s",
        "surface_area", "pore_volume", "fe_num"
    ]

    cat_features = [
        "mof_name", "product", "solvent",
        "metal", "ligand", "co_catalyst"
    ]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, num_features),
        ("cat", cat_pipe, cat_features)
    ])

    return X, y, preprocessor
