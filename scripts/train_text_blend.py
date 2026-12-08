"""Fit a release-text ridge on local archives and blend with a saved combiner."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.feature_extraction.text import TfidfVectorizer

import train_combiner as training
from backtest import read_records
from predict import RELEASE_WORD_PATTERN, ReleaseTextModel, load_combiner, release_text_document


def load_rows(path: Path) -> list[dict]:
    rows = training.trainable(training.outcome_rows(read_records(path), training.quarter_of(path)))
    for row in rows:
        row["release_text"] = release_text_document(row["_record"].get("disclosure"), row["ticker"])
    return rows


def fit_release_text(rows: list[dict], alpha: float, blend_weight: float) -> ReleaseTextModel:
    vectorizer = TfidfVectorizer(token_pattern=RELEASE_WORD_PATTERN, min_df=4, max_df=.95,
                                 max_features=20_000, sublinear_tf=True)
    x = vectorizer.fit_transform([row["release_text"] for row in rows])
    y = np.array([row["y"] for row in rows])
    s = np.array([row["s"] for row in rows])
    quarters = np.array([row["quarter"] for row in rows])
    covariates = []
    for quarter in np.unique(quarters):
        in_quarter = quarters == quarter
        covariates.append(in_quarter.astype(float))
        if np.std(s[in_quarter]) > training.DEGENERATE_SD:
            covariates.append(np.where(in_quarter, s, 0))
    basis, _ = np.linalg.qr(np.column_stack(covariates), mode="reduced")

    def residual(values):
        return values - basis @ (basis.T @ values)

    xt = x.T.tocsr()
    n_terms = x.shape[1]
    # Apply the ridge normal equations without densifying the TF-IDF feature matrix.
    system = LinearOperator((n_terms, n_terms),
                            matvec=lambda v: xt @ residual(x @ v) + alpha * v, dtype=float)
    weights, status = cg(system, xt @ residual(y), rtol=3e-5, maxiter=250)
    if status != 0:
        raise RuntimeError(f"release text ridge solver did not converge ({status})")
    raw_predictions = x @ weights
    spread = float(np.std(raw_predictions))
    if spread <= 1e-12:
        raise ValueError("release text fit produces a constant prediction")
    terms = {term: (float(vectorizer.idf_[i]), float(weights[i]))
             for term, i in vectorizer.vocabulary_.items()}
    return ReleaseTextModel(terms, float(np.mean(raw_predictions)), .10 / spread, blend_weight)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combiner", type=Path, required=True)
    parser.add_argument("--train-files", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout-file", type=Path, required=True,
                        help="evaluate rows that have cached questionnaires in this local archive")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=.5, help="penalty on the TF-IDF ridge weights")
    parser.add_argument("--weight", type=float, default=.15, help="weight of the release-text prediction")
    args = parser.parse_args()
    if not (np.isfinite(args.alpha) and args.alpha > 0 and 0 < args.weight <= 1):
        parser.error("--alpha must be finite and positive, and --weight must be in (0, 1]")
    if args.combiner.resolve() == args.out.resolve():
        parser.error("--out must be separate from the input combiner")
    combiner = load_combiner(args.combiner)
    if combiner is None or combiner.release_text_model is not None:
        parser.error("--combiner must name a loadable combiner without a release-text model")

    holdout_quarter = training.quarter_of(args.holdout_file)
    text_quarters = sorted(training.quarter_of(p) for p in args.train_files)
    if len(set(text_quarters)) != len(text_quarters):
        parser.error("--train-files must contain one archive per quarter")
    if any(q >= holdout_quarter for q in text_quarters + list(combiner.meta.get("quarters", []))):
        parser.error("all training quarters must precede the holdout quarter")
    train = [row for path in args.train_files for row in load_rows(path)]
    text_model = fit_release_text(train, args.alpha, args.weight)
    print(f"release text ridge: {len(train)} training rows, {len(text_model.terms)} terms")

    settings = training.AgentSettings.from_env()
    cached = training.questionnaire_cache(settings).data
    hold = [r for r in load_rows(args.holdout_file)
            if (cached.get(f"{r['event_id']}|{r['ticker']}") or {}).get("answers")]
    if len(hold) < 3:
        parser.error("need at least three holdout rows with cached questionnaire answers")
    documents = {(r["event_id"], r["ticker"]): r["release_text"] for r in hold}
    hold = training.extract_all(hold, settings, workers=4, ask=False, use_questionnaire=True,
                                refresh_context=False)
    for row in hold:
        row["release_text"] = documents[row["event_id"], row["ticker"]]

    model = replace(combiner, release_text_model=text_model, meta=dict(combiner.meta))
    model.meta["release_text_training"] = {"quarters": text_quarters, "n_rows": len(train),
                                           "alpha": args.alpha, "blend_weight": args.weight}
    model.meta["holdout"] = training.report_holdout(model, hold, 0)
    old, new = training.predict_rows(combiner, hold), training.predict_rows(model, hold)
    s, y = np.array([r["s"] for r in hold]), np.array([r["y"] for r in hold])

    def difference(i):
        a = training.delta_r2(new[i], s[i], y[i])
        b = training.delta_r2(old[i], s[i], y[i])
        return a - b if a is not None and b is not None else None

    delta = difference(np.arange(len(hold)))
    ci = training._bootstrap(difference, len(hold), 0)
    model.meta["holdout"]["comparison"] = {"path": str(args.combiner), "delta_r2": training.score(old, hold),
                                             "gain": delta, "paired_ci90": ci}
    print(f"gain versus input combiner: {delta}   paired 90% interval {ci}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
