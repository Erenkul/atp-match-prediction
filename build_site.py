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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


RANK = ["Rank_A", "Rank_B"]
POINTS = ["Pts_A", "Pts_B"]
CONDITIONS = ["Tournament", "Series", "Court", "Surface", "Round", "Best of"]
CATEGORICAL = ["Tournament", "Series", "Court", "Surface", "Round"]

# "Kendi maçını dene" kutusunda seçilebilen etkenler: her seçim için not defterindeki gibi
# yalnız o sütunlarla kurulmuş bir model (sıralama her zaman var).
FEATURE_SETS = {
    "rank": RANK,
    "rank_points": RANK + POINTS,
    "rank_conditions": RANK + CONDITIONS,
    "rank_points_conditions": RANK + POINTS + CONDITIONS,
}


def build_model(columns=COLUMNS):
    """Not defterinin 12. ve 24-26. hücreleri: ön işleme yalnız seçili sütunlarla."""
    numeric = [c for c in COLUMNS if c in columns]
    steps = [
        ("rank_points", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), numeric),
        ("missing_flags", MissingIndicator(features="all"), numeric),
    ]
    categorical = [c for c in CATEGORICAL if c in columns]
    if categorical:
        steps.append(("categories", OneHotEncoder(handle_unknown="ignore"), categorical))
    if "Best of" in columns:
        steps.append(("match_format", "passthrough", ["Best of"]))
    return make_pipeline(ColumnTransformer(steps), LogisticRegression(C=0.1, max_iter=2000))


def export_model(model, columns, accuracy):
    """Tarayıcının aynı hesabı yapması için doldurma, ölçekleme, kategoriler ve katsayılar."""
    prep = model.named_steps["columntransformer"]
    weights = model.named_steps["logisticregression"].coef_[0].tolist()
    numeric = [c for c in COLUMNS if c in columns]
    rank_points = prep.named_transformers_["rank_points"]
    out = {
        "columns": columns,
        "numeric": numeric,
        "median": rank_points.named_steps["impute"].statistics_.tolist(),
        "mean": rank_points.named_steps["scale"].mean_.tolist(),
        "scale": rank_points.named_steps["scale"].scale_.tolist(),
        "intercept": float(model.named_steps["logisticregression"].intercept_[0]),
        "accuracy": accuracy,
    }
    at = 0
    out["weights"] = weights[at:at + len(numeric)]; at += len(numeric)
    out["missingWeights"] = weights[at:at + len(numeric)]; at += len(numeric)
    out["categories"] = {}
    if "categories" in prep.named_transformers_:
        encoder = prep.named_transformers_["categories"]
        for column, values in zip(encoder.feature_names_in_, encoder.categories_):
            out["categories"][column] = {str(v): weights[at + i] for i, v in enumerate(values)}
            at += len(values)
    if "Best of" in columns:
        out["bestOfWeight"] = weights[at]; at += 1
    assert at == len(weights), (at, len(weights))
    return out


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

    # Etken seçimine göre modeller: her biri aynı eğitim kümesiyle, test doğruluğuyla.
    models = {}
    for key, columns in FEATURE_SETS.items():
        m = build_model(columns).fit(train[columns], train["A_won"])
        acc = float((m.predict(test[columns]) == actual).mean())
        models[key] = export_model(m, columns, acc)
        print(f"  {key}: test doğruluğu {acc:.2%}")
    choices = {c: sorted(test[c].dropna().astype(str).unique().tolist()) for c in ["Series", "Court", "Surface", "Round"]}
    recent = ordered[ordered["Date"] >= ordered["Date"].max() - pd.Timedelta(days=365)]
    choices["Tournament"] = sorted(recent["Tournament"].dropna().unique().tolist())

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
    for name, value in [("matches", table), ("model", model_json), ("players", players), ("davis", davis_rows),
                        ("models", {"models": models, "choices": choices})]:
        with open(OUT / f"{name}.json", "w", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Test: {len(test):,} maç, {model_json['testStart']} - {model_json['testEnd']}")
    print(f"Model doğruluğu: {model_json['accuracy']:.2%}, sıralama kuralı: {model_json['ruleAccuracy']:.2%}")
    print(f"Oyuncu: {len(players)}, Davis Cup: {len(davis_rows)} maç")


if __name__ == "__main__":
    main()
