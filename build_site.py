"""Web sitesi için tahmin verisini üretir: docs/data/*.json.

Not defterindeki seçili modelin aynısı kurulur (Logistic Regression, C=0.1, girdiler
sıralama ve ATP puanı) ve aynı zamana göre ayrımla eğitilir. Test dönemindeki her maç için
modelin tahmini, A oyuncusunun kazanma olasılığı, sıralama kuralının tahmini ve gerçek
sonuç yazılır. Site ayrıca modelin katsayılarını alır, böylece tarayıcıda yeni bir maç için
tahmin yapabilir.

Çalıştırma (depo kökünden):  python build_site.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs" / "data"
COLUMNS = ["Rank_A", "Rank_B", "Pts_A", "Pts_B"]


def load_matches():
    """Not defterinin 4-7. hücreleri: temizleme, A/B sırası, zamana göre ayırma."""
    matches = pd.read_csv(ROOT / "data" / "raw" / "atp_tennis.csv")
    data = matches.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    numeric = data[["Rank_1", "Rank_2", "Pts_1", "Pts_2"]].apply(pd.to_numeric, errors="coerce")
    data[["Rank_1", "Rank_2", "Pts_1", "Pts_2"]] = numeric.replace(-1, np.nan)

    name_1 = data["Player_1"].str.strip().str.casefold()
    name_2 = data["Player_2"].str.strip().str.casefold()
    a_is_1 = name_1.le(name_2)
    for field in ["Player", "Rank", "Pts"]:
        first, second = data[f"{field}_1"], data[f"{field}_2"]
        data[f"{field}_A"] = first.where(a_is_1, second)
        data[f"{field}_B"] = second.where(a_is_1, first)
    data["A_won"] = data["Winner"].eq(data["Player_A"]).astype(int)

    ordered = data.sort_values("Date", kind="stable")
    cumulative = ordered.groupby("Date").size().cumsum()
    train_end = (cumulative.iloc[:-1] - len(ordered) * 0.80).abs().idxmin()
    return ordered, ordered["Date"] <= train_end


def build_model():
    """Not defterinin 12. ve 26. hücreleri: yalnız sıralama ve puan sütunları."""
    prep = ColumnTransformer([
        ("rank_points", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), COLUMNS),
        ("missing_flags", MissingIndicator(features="all"), COLUMNS),
    ])
    return make_pipeline(prep, LogisticRegression(C=0.1, max_iter=2000))


def rank_rule(frame, default_class):
    a, b = frame["Rank_A"], frame["Rank_B"]
    can = a.gt(0) & b.gt(0) & a.ne(b)
    return np.where(can, a.lt(b), default_class).astype(int)


def num(value):
    return None if pd.isna(value) else int(value)


def main():
    ordered, train_mask = load_matches()
    train, test = ordered[train_mask], ordered[~train_mask]

    model = build_model().fit(train[COLUMNS], train["A_won"])
    default_class = int(train["A_won"].mode().iloc[0])

    prob_a = model.predict_proba(test[COLUMNS])[:, 1]
    predicted = (prob_a >= 0.5).astype(int)
    rule = rank_rule(test, default_class)
    actual = test["A_won"].to_numpy()

    # Sütun sütun yazılır: 13 bin maçta anahtarları tekrar etmemek için.
    table = {
        "date": test["Date"].dt.strftime("%Y-%m-%d").tolist(),
        "tournament": test["Tournament"].tolist(),
        "series": test["Series"].tolist(),
        "surface": test["Surface"].tolist(),
        "round": test["Round"].tolist(),
        "a": test["Player_A"].tolist(),
        "b": test["Player_B"].tolist(),
        "rankA": [num(v) for v in test["Rank_A"]],
        "rankB": [num(v) for v in test["Rank_B"]],
        "ptsA": [num(v) for v in test["Pts_A"]],
        "ptsB": [num(v) for v in test["Pts_B"]],
        "score": test["Score"].fillna("").tolist(),
        "pA": [round(float(p), 3) for p in prob_a],
        "model": predicted.tolist(),
        "rule": rule.tolist(),
        "actual": actual.tolist(),
    }

    # Tarayıcıdaki tahmin için modelin kendisi: doldurma, ölçekleme ve katsayılar.
    prep = model.named_steps["columntransformer"]
    rank_points = prep.named_transformers_["rank_points"]
    classifier = model.named_steps["logisticregression"]
    weights = classifier.coef_[0]
    model_json = {
        "columns": COLUMNS,
        "median": rank_points.named_steps["impute"].statistics_.tolist(),
        "mean": rank_points.named_steps["scale"].mean_.tolist(),
        "scale": rank_points.named_steps["scale"].scale_.tolist(),
        "weights": weights[:4].tolist(),
        "missingWeights": weights[4:].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "trainEnd": train["Date"].max().strftime("%Y-%m-%d"),
        "testStart": test["Date"].min().strftime("%Y-%m-%d"),
        "testEnd": test["Date"].max().strftime("%Y-%m-%d"),
        "trainMatches": int(len(train)),
        "testMatches": int(len(test)),
        "accuracy": float((predicted == actual).mean()),
        "ruleAccuracy": float((rule == actual).mean()),
    }

    # Her oyuncunun son maçındaki sıralama ve puanı: "kendi maçını dene" için.
    sides = []
    for side in ["A", "B"]:
        part = ordered[["Date", f"Player_{side}", f"Rank_{side}", f"Pts_{side}"]]
        sides.append(part.set_axis(["Date", "Player", "Rank", "Pts"], axis=1))
    last = pd.concat(sides).sort_values("Date", kind="stable").groupby("Player").tail(1)
    last = last[last["Date"] >= ordered["Date"].max() - pd.Timedelta(days=365)]
    last = last.sort_values(["Rank", "Player"], na_position="last")
    players = [
        {"name": r.Player, "rank": num(r.Rank), "pts": num(r.Pts), "last": r.Date.strftime("%Y-%m-%d")}
        for r in last.itertuples()
    ]

    # Kasım 2026 Davis Cup: eğitimde hiç görülmemiş yeni maçlar.
    davis = pd.read_csv(ROOT / "data" / "processed" / "davis_cup_test.csv")
    davis_p = model.predict_proba(davis[COLUMNS])[:, 1]
    davis_rows = [
        {
            "date": r.Date, "a": r.Player_A, "b": r.Player_B,
            "rankA": num(r.Rank_A), "rankB": num(r.Rank_B),
            "ptsA": num(r.Pts_A), "ptsB": num(r.Pts_B),
            "pA": round(float(p), 3), "model": int(p >= 0.5), "actual": int(r.A_won),
        }
        for r, p in zip(davis.itertuples(), davis_p)
    ]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in [("matches", table), ("model", model_json), ("players", players), ("davis", davis_rows)]:
        with open(OUT / f"{name}.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Test: {len(test):,} maç, {model_json['testStart']} - {model_json['testEnd']}")
    print(f"Model doğruluğu: {model_json['accuracy']:.2%}, sıralama kuralı: {model_json['ruleAccuracy']:.2%}")
    print(f"Oyuncu: {len(players)}, Davis Cup: {len(davis_rows)} maç")


if __name__ == "__main__":
    main()
