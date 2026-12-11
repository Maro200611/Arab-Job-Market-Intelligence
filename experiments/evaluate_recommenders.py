"""Offline evaluation for JobPulse job and role recommenders."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    rng = np.random.default_rng(42)

    # Job retrieval is evaluated on the same undated snapshot used by the app.
    pool = pd.read_csv(DATA / "job_pool.csv")
    pool["skills_list"] = pool["skills"].fillna("").apply(
        lambda value: sorted(set(s.strip() for s in str(value).split("|") if s.strip()))
    )
    pool = pool[pool["skills_list"].map(len) >= 3].reset_index(drop=True)
    idf_frame = pd.read_csv(DATA / "skill_idf.csv")
    idf = dict(zip(idf_frame["skill"].astype(str), pd.to_numeric(idf_frame["idf"], errors="coerce").fillna(0.0)))
    n = min(400, len(pool))
    targets = rng.choice(len(pool), size=n, replace=False)
    methods = ("hybrid", "cosine", "weighted_jaccard", "coverage")
    query_rows = []
    for target in targets:
        skills = set(pool.iloc[target]["skills_list"])
        shuffled = rng.permutation(sorted(skills))
        hide_n = max(1, int(round(len(skills) * 0.4)))
        hidden = set(shuffled[:hide_n])
        query = skills - hidden
        query_rows.append({"target": int(target), "query": query, "hidden": hidden})
    # Select the retrieval scoring rule on validation queries; report only on held-out queries.
    split_at = max(1, int(round(len(query_rows) * 0.5)))
    validation_queries, test_queries = query_rows[:split_at], query_rows[split_at:]

    def rank_jobs(query, target, method):
        qnorm = np.sqrt(sum(max(0.0, idf.get(s, 0.0)) ** 2 for s in query))
        scored = []
        for candidate_index, candidate in enumerate(pool["skills_list"]):
            if candidate_index == target:
                continue
            cset = set(candidate)
            matched = cset & query
            weights = {s: max(0.0, idf.get(s, 0.0)) for s in cset}
            total = sum(weights.values())
            cnorm = np.sqrt(sum(w*w for w in weights.values()))
            matched_weight = sum(weights[s] for s in matched)
            coverage = matched_weight / max(total, 1e-12)
            cosine = matched_weight / (cnorm*qnorm + 1e-12) if cnorm > 0 and qnorm > 0 else 0.0
            union_weight = sum(max(0.0, idf.get(s, 0.0)) for s in (cset | query))
            weighted_jaccard = matched_weight / max(union_weight, 1e-12)
            if method == "cosine":
                score = cosine
            elif method == "weighted_jaccard":
                score = weighted_jaccard
            elif method == "coverage":
                score = coverage
            else:
                score = 0.5 * cosine + 0.5 * weighted_jaccard
            scored.append((score, candidate_index))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [idx for _, idx in scored[:10]]

    def score_retrieval(queries, method):
        precisions, recalls, reciprocal = [], [], []
        for item in queries:
            ranked = rank_jobs(item["query"], item["target"], method)
            hidden = item["hidden"]
            relevant = [idx for idx in ranked if set(pool.iloc[idx]["skills_list"]) & hidden]
            found_hidden = set()
            for idx in ranked:
                found_hidden.update(set(pool.iloc[idx]["skills_list"]) & hidden)
            precisions.append(len(relevant) / 10.0)
            recalls.append(len(found_hidden) / max(len(hidden), 1))
            reciprocal.append(1.0 / (ranked.index(relevant[0]) + 1) if relevant else 0.0)
        return {
            "precision_at_10": float(np.mean(precisions)) if precisions else None,
            "hidden_skill_recall_at_10": float(np.mean(recalls)) if recalls else None,
            "mean_reciprocal_rank": float(np.mean(reciprocal)) if reciprocal else None,
            "queries": len(queries),
        }

    validation_retrieval = {method: score_retrieval(validation_queries, method) for method in methods}
    selected_job_method = max(
        methods,
        key=lambda method: (
            validation_retrieval[method]["precision_at_10"] or 0,
            validation_retrieval[method]["hidden_skill_recall_at_10"] or 0,
            validation_retrieval[method]["mean_reciprocal_rank"] or 0,
        ),
    )
    job_test_metrics = score_retrieval(test_queries, selected_job_method)
    random_precision, random_recall = [], []
    for item in test_queries:
        candidates = rng.choice([i for i in range(len(pool)) if i != item["target"]],
                                size=min(10, max(len(pool)-1, 1)), replace=False)
        relevant = [int(i) for i in candidates if set(pool.iloc[int(i)]["skills_list"]) & item["hidden"]]
        found = set()
        for idx in candidates:
            found.update(set(pool.iloc[int(idx)]["skills_list"]) & item["hidden"])
        random_precision.append(len(relevant) / 10.0)
        random_recall.append(len(found) / max(len(item["hidden"]), 1))
    job_test_metrics["random_precision_at_10"] = float(np.mean(random_precision)) if random_precision else None
    job_test_metrics["random_hidden_skill_recall_at_10"] = float(np.mean(random_recall)) if random_recall else None

    # Role fit is evaluated on historical ads with a per-role 80/20 holdout.
    jobs = pd.read_csv(DATA / "dashboard_jobs.csv")
    skills = pd.read_csv(DATA / "job_skills.csv", dtype={"job_id": str})
    jobs["job_id"] = jobs["job_id"].astype(str)
    skills["job_id"] = skills["job_id"].astype(str)
    skills["skill"] = skills["skill"].fillna("").astype(str).str.strip()
    if "is_generic" in skills:
        skills = skills[~skills["is_generic"].astype(str).str.lower().isin(["true", "1"])]
    by_job = skills[skills["skill"] != ""].groupby("job_id")["skill"].agg(lambda x: sorted(set(x)))
    role_df = jobs.drop_duplicates("job_id").copy()
    role_df["skills_list"] = role_df["job_id"].map(by_job).apply(lambda x: x if isinstance(x, list) else [])
    role_df = role_df[role_df["role"].notna() & (role_df["role"].astype(str) != "Other")]
    # Three-way, per-role split: fit on train, choose method on validation,
    # and report once on an untouched test set.
    train_ids, val_ids, test_ids = [], [], []
    for _, group in role_df.groupby("role"):
        indices = rng.permutation(group.index.to_numpy())
        n_group = len(indices)
        n_train = max(1, int(round(n_group * 0.60)))
        n_val = max(1, int(round(n_group * 0.20))) if n_group >= 5 else 0
        if n_train + n_val >= n_group:
            n_val = max(0, n_group - n_train - 1)
        train_ids.extend(indices[:n_train])
        val_ids.extend(indices[n_train:n_train + n_val])
        test_ids.extend(indices[n_train + n_val:])
    train, validation, test = role_df.loc[train_ids], role_df.loc[val_ids], role_df.loc[test_ids]

    profiles = {}
    for role, group in train.groupby("role"):
        counts = {}
        for row_skills in group["skills_list"]:
            for skill in set(row_skills):
                counts[skill] = counts.get(skill, 0) + 1
        profiles[str(role)] = {s: count / max(len(group), 1) for s, count in counts.items()}
    role_count = max(len(profiles), 1)
    skill_role_counts = {
        skill: sum(skill in profile for profile in profiles.values())
        for profile in profiles.values() for skill in profile
    }

    def role_weights(role, method):
        profile = profiles[role]
        if method == "baseline":
            return profile
        return {
            skill: weight * np.log1p(role_count / max(skill_role_counts.get(skill, 1), 1))
            for skill, weight in profile.items()
        }

    def score_row(row, method):
        query = set(row["query_skills"])
        scores = {}
        for role in profiles:
            weights = role_weights(role, method)
            matched_weight = sum(weights.get(skill, 0.0) for skill in query)
            total_weight = sum(weights.values())
            coverage = matched_weight / max(total_weight, 1e-12)
            role_norm = np.sqrt(sum(value * value for value in weights.values()))
            query_norm = np.sqrt(max(len(query), 1))
            cosine = matched_weight / max(role_norm * query_norm, 1e-12)
            if method == "hybrid":
                score = 0.5 * coverage + 0.5 * cosine
            elif method == "cosine":
                score = cosine
            else:
                score = coverage
            scores[role] = score
        return sorted(scores, key=lambda role: (-scores[role], role))

    def masked_rows(frame):
        prepared = []
        for _, row in frame.iterrows():
            row_skills = list(row["skills_list"])
            if len(row_skills) < 3:
                continue
            hide_n = max(1, int(round(len(row_skills) * 0.4)))
            keep_n = max(1, len(row_skills) - hide_n)
            query = set(rng.permutation(row_skills)[:keep_n])
            prepared.append({"query_skills": query, "actual": str(row["role"])})
        return prepared

    validation_rows = masked_rows(validation)
    test_rows = masked_rows(test)

    def evaluate_role(rows, method):
        if not rows:
            return {"top1": None, "top3": None, "evaluated": 0}
        top1 = top3 = 0
        for row in rows:
            ranked = score_row(row, method)
            actual = row["actual"]
            top1 += int(bool(ranked) and ranked[0] == actual)
            top3 += int(actual in ranked[:3])
        return {"top1": top1 / len(rows), "top3": top3 / len(rows), "evaluated": len(rows)}

    # Hyperparameter/method choice is validation-only; final figures use test only.
    validation_results = {
        method: evaluate_role(validation_rows, method)
        for method in ("baseline", "distinctive", "cosine", "hybrid")
    }
    selected_method = max(
        validation_results,
        key=lambda method: (
            validation_results[method]["top1"] or 0,
            validation_results[method]["top3"] or 0,
        ),
    )
    test_metrics = evaluate_role(test_rows, selected_method)

    result = {
        "protocol": "seed=42; source job excluded; retrieval relevance = candidate contains a held-out target skill; hide 40% of target skills; select job retrieval scoring on first half validation queries and report on second half test queries; role split 60/20/20 by role; fit on train, choose among baseline, role-distinctive, cosine, and hybrid on validation, report untouched test",
        "job_recommender": {
            "eligible_jobs": int(len(pool)), "sampled_queries": int(n),
            "validation_methods": validation_retrieval,
            "selected_method": selected_job_method,
            **job_test_metrics,
        },
        "role_recommender": {
            "training_jobs": int(len(train)), "validation_jobs": int(len(validation)), "test_jobs_evaluated": int(test_metrics["evaluated"]),
            "selected_method": selected_method,
            "validation_methods": validation_results,
            "top1_role_accuracy": test_metrics["top1"], "top3_role_accuracy": test_metrics["top3"],
            "role_count": int(len(profiles)),
        },
        "caution": "Simulated offline evaluation; not a real-user success or hiring probability."
    }
    (OUT / "recommender_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
