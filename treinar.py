"""
Treina modelo para um ou todos os movimentos coletados.

Uso:
    python treinar.py <nome_movimento>   # treina um específico
    python treinar.py --todos            # treina todos os CSVs em dados/
    python treinar.py pular
    python treinar.py --todos
"""
import sys
import os
import pickle
import glob

import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DATA_DIR, MODEL_DIR


def treinar_movimento(csv_path: str) -> None:
    nome = os.path.splitext(os.path.basename(csv_path))[0]
    print(f"\n--- Treinando: {nome} ---")

    df = pd.read_csv(csv_path)
    if df.empty or len(df) < 4:
        print(f"  Poucos dados em {csv_path}, pulando.")
        return

    X = df.iloc[:, 1:].values
    y = df.iloc[:, 0].values
    classes = sorted(df.iloc[:, 0].unique())
    print(f"  Classes: {classes}")
    print(f"  Amostras: {len(df)}")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

    modelo = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    modelo.fit(X_train, y_train)

    acc = modelo.score(X_test, y_test)
    print(f"  Acurácia (teste): {acc:.1%}")
    print(classification_report(y_test, modelo.predict(X_test), zero_division=0))

    os.makedirs(MODEL_DIR, exist_ok=True)
    pkl_path = os.path.join(MODEL_DIR, f"{nome}.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump({"modelo": modelo, "classes": classes}, f)

    print(f"  Modelo salvo em: {pkl_path}")


def listar_csvs() -> list[str]:
    return sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    arg = sys.argv[1]

    if arg == "--todos":
        csvs = listar_csvs()
        if not csvs:
            print(f"Nenhum CSV encontrado em {DATA_DIR}/")
            sys.exit(1)
        for csv in csvs:
            treinar_movimento(csv)
    else:
        csv_path = os.path.join(DATA_DIR, f"{arg}.csv")
        if not os.path.exists(csv_path):
            print(f"Arquivo não encontrado: {csv_path}")
            sys.exit(1)
        treinar_movimento(csv_path)
