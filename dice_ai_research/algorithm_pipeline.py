from algorithm_lab import (
    analyze_prediction_failures,
    benjamini_hochberg,
    confidence_assessment,
    dataset_fingerprint,
    detect_distribution_drift,
    evaluate_algorithm,
    generate_candidates,
    independent_verification,
    predict_total,
    skeptical_review,
    validate_algorithm_definition,
    verify_against_baselines,
)


def run_algorithm_experiments(
    records,
    research_store,
    max_experiments=20,
    min_train=30,
    gemini_proposals=(),
):
    research_store.reconcile_predictions(records)
    fingerprint = dataset_fingerprint(records)
    parents = research_store.list_algorithms(limit=100, status="PROMISING")
    candidates = generate_candidates(parents, max_experiments)
    eliminated_ids = {
        algorithm["id"]
        for algorithm in research_store.list_algorithms(limit=1000)
        if algorithm["status"] == "ELIMINATED"
    }

    for proposal_index, proposal in enumerate(gemini_proposals or []):
        if not isinstance(proposal, dict):
            continue
        if len(candidates) >= max_candidates:
            break
        name = str(proposal.get("name", f"gemini_novel_{proposal_index + 1}")).strip()
        definition = proposal.get("definition")
        hypothesis = str(proposal.get("hypothesis", "")).strip()
        if not name or not isinstance(definition, dict):
            continue
        candidates.append({
            "name": name,
            "definition": definition,
            "parents": [],
            "hypothesis": hypothesis,
            "discovery_type": "AI_PROPOSED_NOVEL",
        })
    evaluated = []

    for candidate in candidates:
        validity = validate_algorithm_definition(candidate["definition"])
        if not validity["valid"]:
            evaluated.append({
                **candidate,
                "id": None,
                "generation": 0,
                "metrics": {
                    "status": "invalid_definition",
                    "reason": validity["reason"],
                },
                "reused": False,
                "comparison": {
                    "status": "INVALID",
                    "verified": False,
                    "reason": validity["reason"],
                },
                "discovery_type": "INVALID",
            })
            continue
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
        if algorithm_id in eliminated_ids:
            continue
        queue_item = research_store.enqueue_experiment(
            candidate["definition"],
            priority=max(0.0, 1.0 / max(1, len(candidate["parents"]) + 1)),
            algorithm_id=algorithm_id,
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
                "discovery_type": (
                    candidate.get("discovery_type")
                    or ("VARIANT" if candidate["parents"] else "NOVEL")
                ),
                "hypothesis": candidate.get("hypothesis"),
                "queue": queue_item,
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
        if candidate.get("id") is None:
            continue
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
    online_verification = []
    online_min_samples = 20
    baseline_candidates = {
        candidate["id"]: candidate
        for candidate in evaluated
        if candidate["definition"]["family"] in {"theoretical", "uniform"}
        and candidate.get("id") is not None
    }
    newly_eliminated_ids = set()
    for candidate in evaluated:
        if candidate.get("id") is None or candidate["id"] in eliminated_ids:
            continue
        online_metrics = research_store.get_online_metrics(candidate["id"])
        candidate["online_metrics"] = online_metrics
        if online_metrics["status"] != "OK" or online_metrics["samples"] < online_min_samples:
            continue
        baselines_ok = True
        improves_all = True
        for baseline in baseline_candidates.values():
            baseline_metrics = research_store.get_online_metrics(baseline["id"])
            if baseline_metrics["status"] != "OK" or baseline_metrics["samples"] < online_min_samples:
                baselines_ok = False
                break
            improved = (
                online_metrics["log_loss"] < baseline_metrics["log_loss"]
                and online_metrics["brier_score"] < baseline_metrics["brier_score"]
            )
            improves_all = improves_all and improved
        if baselines_ok:
            if improves_all:
                online_status = "ONLINE_PROMISING"
            else:
                online_status = "ELIMINATED"
                newly_eliminated_ids.add(candidate["id"])
                eliminated_ids.add(candidate["id"])
                research_store.update_algorithm_status(candidate["id"], "ELIMINATED")
            online_verification.append({
                "algorithm_id": candidate["id"],
                "algorithm_name": candidate["name"],
                "status": online_status,
                "samples": online_metrics["samples"],
                "online_metrics": online_metrics,
            })

    predicted_round = records[-1].get("round_no") if records else None
    predicted_session = records[-1].get("session") if records else None
    if predicted_round is not None:
        try:
            next_round = int(predicted_round) + 1
        except (TypeError, ValueError):
            next_round = str(predicted_round)
    else:
        next_round = None

    prediction_entries = []
    for candidate in evaluated:
        if (
            candidate.get("id") is None
            or candidate["id"] in eliminated_ids
            or candidate["metrics"].get("status") != "ok"
        ):
            continue
        probabilities = predict_total(records, candidate["definition"])
        prediction_id = research_store.save_prediction(
            candidate["id"],
            probabilities,
            session=predicted_session,
            round_no=next_round,
        )
        prediction_entries.append({
            "prediction_id": prediction_id,
            "algorithm_id": candidate["id"],
            "algorithm_name": candidate["name"],
            "session": predicted_session,
            "round_no": str(next_round) if next_round is not None else None,
            "probabilities": probabilities,
            "locked": True,
        })

    independent = {}
    failure_analysis = {}
    confidence = {}
    skeptical = {}
    if best:
        independent = independent_verification(
            records,
            best["definition"],
            baselines,
            min_train=min_train,
        )
        failure_analysis = analyze_prediction_failures(
            records,
            best["definition"],
            min_train=min_train,
        )
        confidence = confidence_assessment(best["metrics"], baselines)
        skeptical = skeptical_review(
            best["metrics"],
            baselines,
            candidate_count=len(evaluated),
            multiple_testing=benjamini_hochberg(
                [0.05 if item["comparison"].get("status") == "PROMISING" else 0.5
                 for item in evaluated
                 if item["metrics"].get("status") == "ok"]
            ),
        )
    drift = detect_distribution_drift(records)
    queue_status = research_store.list_experiment_queue(limit=max_experiments)
    return {
        "dataset_fingerprint": fingerprint,
        "candidates_generated": len(candidates),
        "evaluated": len(evaluated),
        "results": evaluated,
        "online_predictions": prediction_entries,
        "online_verification": online_verification,
        "independent_verification_lab": independent,
        "failure_analysis": failure_analysis,
        "data_drift": drift,
        "confidence_assessment": confidence,
        "skeptical_review": skeptical,
        "experiment_queue": queue_status,
        "best_candidate": (
            {
                "id": best["id"],
                "name": best["name"],
                "generation": best["generation"],
                "metrics": best["metrics"],
                "discovery_type": best.get("discovery_type", "VARIANT"),
                "hypothesis": best.get("hypothesis"),
                "confidence": confidence,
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
