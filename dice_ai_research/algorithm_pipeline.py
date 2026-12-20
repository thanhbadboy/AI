from algorithm_lab import (
    dataset_fingerprint,
    evaluate_algorithm,
    generate_candidates,
    verify_against_baselines,
)


def run_algorithm_experiments(records, research_store, max_experiments=20, min_train=30):
    fingerprint = dataset_fingerprint(records)
    parents = research_store.list_algorithms(limit=100, status="PROMISING")
    candidates = generate_candidates(parents, max_experiments)
    evaluated = []

    for candidate in candidates:
        parent_generations = [
            parent["generation"]
            for parent in parents
            if parent["id"] in candidate["parents"]
        ]
        generation = max(parent_generations, default=0) + 1
        algorithm_id = research_store.register_algorithm(
            candidate["name"],
            candidate["definition"],
            parents=candidate["parents"],
            generation=generation,
        )
        previous_experiment = research_store.get_experiment(algorithm_id, fingerprint)
        if previous_experiment:
            metrics = previous_experiment["metrics"]["metrics"]
        else:
            metrics = evaluate_algorithm(
                records,
                candidate["definition"],
                min_train=min_train,
            )
        evaluated.append(
            {
                **candidate,
                "id": algorithm_id,
                "generation": generation,
                "metrics": metrics,
                "reused": previous_experiment is not None,
            }
        )

    baselines = {
        candidate["name"]: candidate["metrics"]
        for candidate in evaluated
        if candidate["definition"]["family"] in {"theoretical", "uniform"}
    }
    if "theoretical_dice_total" not in baselines or "uniform_total" not in baselines:
        raise RuntimeError("Theoretical and uniform baselines must both be generated")

    for candidate in evaluated:
        if candidate["definition"]["family"] in {"theoretical", "uniform"}:
            comparison = {
                "status": "BASELINE",
                "verified": False,
                "reason": "Reference model; not a discovered algorithm.",
            }
            algorithm_status = "BASELINE"
        else:
            comparison = verify_against_baselines(candidate["metrics"], baselines)
            algorithm_status = comparison["status"]

        candidate["comparison"] = comparison
        research_store.update_algorithm_status(candidate["id"], algorithm_status)
        if not candidate["reused"]:
            research_store.save_experiment(
                candidate["id"],
                fingerprint,
                {"metrics": candidate["metrics"], "comparison": comparison},
                algorithm_status,
            )

    eligible = [
        candidate
        for candidate in evaluated
        if candidate["metrics"].get("status") == "ok"
        and candidate["definition"]["family"] not in {"theoretical", "uniform"}
    ]
    best = min(eligible, key=lambda item: item["metrics"]["log_loss"]) if eligible else None
    verification = (
        best["comparison"]
        if best
        else {
            "status": "INSUFFICIENT_EVIDENCE",
            "verified": False,
            "reason": "No candidate had enough data for evaluation.",
        }
    )
    return {
        "dataset_fingerprint": fingerprint,
        "candidates_generated": len(candidates),
        "evaluated": len(evaluated),
        "results": evaluated,
        "best_candidate": (
            {
                "id": best["id"],
                "name": best["name"],
                "generation": best["generation"],
                "metrics": best["metrics"],
            }
            if best
            else None
        ),
        "verification": verification,
        "baselines": {
            name: baselines[name]
            for name in ("theoretical_dice_total", "uniform_total")
        },
        "warning": (
            "PROMISING is not a discovery. Candidates need independent replication "
            "and multiple-testing correction before any predictive claim."
        ),
    }
