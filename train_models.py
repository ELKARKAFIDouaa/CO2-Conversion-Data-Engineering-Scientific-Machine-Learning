import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report

from xgboost import XGBClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# =====================
# 1. Charger dataset
# =====================
df = pd.read_csv("data/AYA_analyse.csv")

X = df.drop("performance", axis=1)
y = df["performance"]

# =====================
# 2. Nettoyage
# =====================
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X[cat_cols] = X[cat_cols].fillna("Unknown")

# =====================
# 3. Encodage
# =====================
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

joblib.dump(encoders, "models/encoders.pkl")

# Encoder cible
label_encoder = LabelEncoder()
y_enc = label_encoder.fit_transform(y)

joblib.dump(label_encoder, "models/label_encoder.pkl")

# =====================
# 4. Normalisation
# =====================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

joblib.dump(scaler, "models/scaler.pkl")

# =====================
# 5. Split
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42
)

# =====================
# 6. XGBOOST
# =====================
xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)
joblib.dump(xgb_model, "models/xgb_model.pkl")

# =====================
# 7. ANN
# =====================
y_cat = to_categorical(y_train, 3)

classes = np.unique(y_train)
weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weights = dict(enumerate(weights))

ann = Sequential()
ann.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))
ann.add(Dropout(0.3))
ann.add(Dense(32, activation='relu'))
ann.add(Dropout(0.2))
ann.add(Dense(3, activation='softmax'))

ann.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

ann.fit(
    X_train, y_cat,
    epochs=50,
    batch_size=16,
    class_weight=class_weights,
    verbose=1
)

ann.save("models/ann_model.h5")

print("Modèles entraînés et sauvegardés.")
