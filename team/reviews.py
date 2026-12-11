"""
Task 7 - Reviews (NLP): Naive Bayes vs linear SVM
=================================================
Trains MultinomialNB and LinearSVC on TF-IDF features of reviews_labelled.csv, finds reviews
where the two models predict DIFFERENT labels, and writes an explanation for each one that is
built from the words that really pushed each model (not generic text).

Run from the team folder:   python reviews.py
Optional:                   python reviews.py path/to/reviews_labelled.csv
Output:                     results_task7.json   (review_id, nb_pred, svm_pred, why)

NOTE: the review text is only PRINTED on screen so you can read it. It is NOT saved in the
JSON, because labelled review text must not be inside the submission ZIP.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

TEAM_DIR = Path(__file__).resolve().parent
CANDIDATES = [TEAM_DIR.parent / d / "reviews" / "reviews_labelled.csv" for d in ("commen", "common", "CairoGo_common")] + [
    TEAM_DIR.parent / "reviews" / "reviews_labelled.csv",
    TEAM_DIR / "reviews" / "reviews_labelled.csv",
    TEAM_DIR / "reviews_labelled.csv",
]


def find_csv() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    for c in CANDIDATES:
        if c.exists():
            return c
    raise SystemExit("reviews_labelled.csv not found. Run:  python reviews.py <path to reviews_labelled.csv>")


CSV = find_csv()
N_EXPLAIN = 6                       # the PDF needs at least 5


def top_words(vocab, weights, k=3):
    idx = np.argsort(-weights)[:k]
    return [vocab[i] for i in idx if weights[i] > 0]


def main() -> None:
    df = pd.read_csv(CSV)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["rating_label"], test_size=0.20, random_state=42, stratify=df["rating_label"])

    vec = TfidfVectorizer(stop_words="english")
    A, B = vec.fit_transform(X_tr), vec.transform(X_te)
    nb = MultinomialNB().fit(A, y_tr)
    svm = LinearSVC(random_state=42).fit(A, y_tr)
    nb_pred, svm_pred = nb.predict(B), svm.predict(B)
    vocab = np.asarray(vec.get_feature_names_out())

    print("--- Model quality on the held-out 20% ---")
    for name, pred in [("Naive Bayes", nb_pred), ("Linear SVM", svm_pred)]:
        print(f"{name:12s} accuracy {accuracy_score(y_te, pred):.3f}   macro-F1 {f1_score(y_te, pred, average='macro'):.3f}"
              f"   labels it ever predicts: {sorted(str(c) for c in set(pred))}")
    share_top2 = float(np.isin(nb_pred, ["Very good", "Excellent"]).mean())
    print(f"NB predicts only 'Very good'/'Excellent' for {share_top2:.1%} of reviews (class prior + long-text bias)")

    differ = nb_pred != svm_pred
    print(f"\nDisagreements: {int(differ.sum())} of {len(y_te)} reviews")
    print(pd.crosstab(pd.Series(nb_pred[differ], name="NB says"), pd.Series(svm_pred[differ], name="SVM says")))

    # ---- choose reviews: one per different (nb, svm) pair, short enough to read -------------------
    te = pd.DataFrame({"review_id": df.loc[X_te.index, "review_id"].to_numpy(), "text": X_te.to_numpy(),
                       "true": y_te.to_numpy(), "nb": nb_pred, "svm": svm_pred})
    te["n_words"] = te["text"].str.split().str.len()
    te["pos"] = np.arange(len(te))
    cand = te[differ & te["n_words"].between(15, 60)]
    pairs = cand.groupby(["nb", "svm"]).size().sort_values(ascending=False).index
    picked = [cand[(cand.nb == a) & (cand.svm == b)].sort_values(["n_words", "review_id"]).iloc[0] for a, b in pairs][:N_EXPLAIN]

    class_idx = {c: i for i, c in enumerate(nb.classes_)}
    out = []
    for r in picked:
        x = B[int(r["pos"])]
        dense = x.toarray().ravel()
        c_nb, c_svm = class_idx[r["nb"]], class_idx[r["svm"]]
        svm_words = top_words(vocab, svm.coef_[c_svm] * dense)                              # pushed SVM to its label
        nb_gap = dense * (nb.feature_log_prob_[c_nb] - nb.feature_log_prob_[c_svm])          # words favouring NB's label
        nb_words = top_words(vocab, nb_gap)
        prior_gap = float(nb.class_log_prior_[c_nb] - nb.class_log_prior_[c_svm])
        words_gap = float(nb_gap.sum())
        svm_part = (f"SVM chose '{r['svm']}' because words such as {', '.join(svm_words)} push its linear boundary toward that label"
                    if svm_words else f"SVM chose '{r['svm']}' from the overall mix of many small word weights")
        nb_list = ", ".join(nb_words) if nb_words else "no single standout word"
        if prior_gap >= 0.5 and prior_gap >= words_gap:
            extra = (f"while the words add little ({words_gap:+.2f})" if words_gap < 0.5 * prior_gap
                     else f"and the words push the same way ({words_gap:+.2f} from {nb_list})")
            nb_part = (f"Naive Bayes chose '{r['nb']}' mainly because its class prior favours that frequent label "
                       f"({prior_gap:+.2f} log-units, and it only ever predicts Very good or Excellent) {extra}")
        elif words_gap > max(prior_gap, 0.0):
            nb_part = (f"Naive Bayes chose '{r['nb']}' mainly because words such as {nb_list} favour it over '{r['svm']}' "
                       f"({words_gap:+.2f} log-units, more than the prior gap of {prior_gap:+.2f})")
        else:
            nb_part = (f"Naive Bayes chose '{r['nb']}' by a small margin (prior {prior_gap:+.2f}, words {words_gap:+.2f} "
                       f"from {nb_list}) because it treats every word as independent evidence")
        why = f"{svm_part}; {nb_part}."
        out.append({"review_id": int(r["review_id"]) if str(r["review_id"]).lstrip("-").isdigit() else str(r["review_id"]),
                    "nb_pred": r["nb"], "svm_pred": r["svm"], "why": why})
        print(f"\n[{r['review_id']}] true={r['true']} | NB={r['nb']} | SVM={r['svm']} | {r['n_words']} words")
        print("   TEXT:", r["text"][:400])
        print("   WHY :", why)

    (TEAM_DIR / "results_task7.json").write_text(
        json.dumps({"review_disagreements": out,
                    "evidence": {"nb_accuracy": round(float(accuracy_score(y_te, nb_pred)), 4),
                                 "svm_accuracy": round(float(accuracy_score(y_te, svm_pred)), 4),
                                 "nb_share_predicting_top2": round(share_top2, 4),
                                 "n_disagreements": int(differ.sum()), "n_test": int(len(y_te))}},
                   indent=2), encoding="utf-8")
    print("\nWrote results_task7.json")


if __name__ == "__main__":
    main()