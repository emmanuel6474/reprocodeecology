from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from numpy.linalg import cond, inv, norm, solve
from scipy.optimize import root
from scipy.stats import norm as gaussian, spearmanr

NETWORKS = ("competition", "mutualism", "predator_prey", "modular_mixed")
UTILITIES = ("target", "softmin", "logmean")
STRATEGIES = ("random", "strongest", "net_effect", "decision", "rank_risk")
REPOSITORY = "https://github.com/emmanuel6474/reprocodeecology"


def rng_for(seed: int, *parts: int) -> np.random.Generator:
    value = int(seed)
    modulus = 2**63 - 1
    for part in parts:
        value = (value * 6364136223846793005 + int(part) + 1442695040888963407) % modulus
    return np.random.default_rng(value)


def make_matrix(species: int, kind: str, rng: np.random.Generator, connectance: float = 0.35, row_sum_bound: float = 0.65, diagonal_strength: float = 1.0) -> np.ndarray:
    matrix = np.zeros((species, species), dtype=float)
    np.fill_diagonal(matrix, -diagonal_strength)
    if kind == "competition":
        mask = rng.random((species, species)) < connectance
        np.fill_diagonal(mask, False)
        values = -rng.lognormal(-2.0, 0.55, (species, species))
        matrix[mask] = values[mask]
    elif kind == "mutualism":
        mask = rng.random((species, species)) < connectance
        np.fill_diagonal(mask, False)
        values = rng.lognormal(-2.2, 0.55, (species, species))
        matrix[mask] = values[mask]
    elif kind == "predator_prey":
        for i in range(species):
            for j in range(i + 1, species):
                if rng.random() < connectance:
                    first = rng.lognormal(-2.0, 0.5)
                    second = rng.lognormal(-2.0, 0.5)
                    if rng.random() < 0.5:
                        matrix[i, j], matrix[j, i] = -first, second
                    else:
                        matrix[i, j], matrix[j, i] = first, -second
    elif kind == "modular_mixed":
        blocks = np.array_split(np.arange(species), 3 if species >= 12 else 2)
        block_id = np.empty(species, dtype=int)
        for block, members in enumerate(blocks):
            block_id[members] = block
        for i in range(species):
            for j in range(species):
                if i == j:
                    continue
                probability = min(0.9, connectance * 1.8) if block_id[i] == block_id[j] else connectance * 0.25
                if rng.random() < probability:
                    sign = -1 if rng.random() < (0.8 if block_id[i] == block_id[j] else 0.5) else 1
                    matrix[i, j] = sign * rng.lognormal(-2.1, 0.65)
    else:
        raise ValueError(kind)
    for i in range(species):
        off = np.arange(species) != i
        total = np.sum(np.abs(matrix[i, off]))
        bound = row_sum_bound * diagonal_strength
        if total > bound:
            matrix[i, off] *= bound / total
    return matrix


def make_actions(matrix: np.ndarray, baseline: np.ndarray, number_actions: int, rng: np.random.Generator, sparsity: float = 0.25, magnitude: float = 0.12, tradeoff: float = 0.25, rank: int | None = None) -> np.ndarray:
    species = len(baseline)
    if rank is None or rank >= number_actions:
        actions = np.zeros((species, number_actions), dtype=float)
        for action in range(number_actions):
            count = max(1, int(round(species * sparsity)))
            positive = rng.choice(species, size=count, replace=False)
            vector = np.zeros(species)
            vector[positive] = rng.uniform(0.5, 1.5, count)
            remaining = np.setdiff1d(np.arange(species), positive)
            if len(remaining) and tradeoff > 0:
                negative = rng.choice(remaining, size=min(max(1, count // 2), len(remaining)), replace=False)
                vector[negative] = -tradeoff * rng.uniform(0.4, 1.0, len(negative))
            actions[:, action] = magnitude * vector / norm(vector)
    else:
        basis = rng.normal(size=(species, rank))
        basis, _ = np.linalg.qr(basis)
        coefficients = rng.normal(size=(rank, number_actions))
        actions = magnitude * basis @ coefficients
        actions /= np.maximum(np.linalg.norm(actions, axis=0, keepdims=True), 1e-12)
        actions *= magnitude
    scale = 1.0
    inverse = inv(matrix)
    while scale > 1e-5:
        outcomes = baseline[:, None] - inverse @ (actions * scale)
        if outcomes.min() > 0.08:
            return actions * scale
        scale *= 0.8
    return actions * scale


def outcomes(matrix: np.ndarray, baseline: np.ndarray, actions: np.ndarray) -> np.ndarray:
    return baseline[:, None] - solve(matrix, actions)


def utility(values: np.ndarray, kind: str, weights: np.ndarray | None, temperature: float = 0.08) -> float:
    if kind == "target":
        return float(weights @ values)
    if kind == "softmin":
        transformed = -values / temperature
        maximum = transformed.max()
        return float(-temperature * (maximum + np.log(np.exp(transformed - maximum).sum())))
    if kind == "logmean":
        return float(np.log(np.maximum(values, 1e-12)).mean())
    raise ValueError(kind)


def utility_gradient(values: np.ndarray, kind: str, weights: np.ndarray | None, temperature: float = 0.08) -> np.ndarray:
    if kind == "target":
        return weights.copy()
    if kind == "softmin":
        transformed = -values / temperature
        transformed -= transformed.max()
        result = np.exp(transformed)
        return result / result.sum()
    if kind == "logmean":
        return 1.0 / (len(values) * np.maximum(values, 1e-12))
    raise ValueError(kind)


def objective_weights(species: int, kind: str, rng: np.random.Generator, focal: np.ndarray | None = None) -> np.ndarray | None:
    if kind != "target":
        return None
    if focal is None:
        focal = rng.choice(species, size=max(1, species // 5), replace=False)
    weights = np.zeros(species)
    weights[focal] = rng.uniform(0.5, 1.5, len(focal))
    return weights / weights.sum()


def choose(matrix: np.ndarray, baseline: np.ndarray, actions: np.ndarray, kind: str, weights: np.ndarray | None) -> tuple[int, np.ndarray, np.ndarray]:
    prediction = outcomes(matrix, baseline, actions)
    values = np.array([utility(prediction[:, k], kind, weights) for k in range(actions.shape[1])])
    return int(values.argmax()), values, prediction


def derivative_gap(matrix: np.ndarray, actions: np.ndarray, predicted: np.ndarray, kind: str, weights: np.ndarray | None, best: int, alternative: int) -> np.ndarray:
    inverse = inv(matrix)
    first = np.outer(utility_gradient(predicted[:, best], kind, weights) @ inverse, inverse @ actions[:, best])
    second = np.outer(utility_gradient(predicted[:, alternative], kind, weights) @ inverse, inverse @ actions[:, alternative])
    return first - second


def make_covariance(candidate_indices: np.ndarray, standard_deviations: np.ndarray, rng: np.random.Generator, correlation: float = 0.0, groups: int = 4) -> np.ndarray:
    count = len(candidate_indices)
    if correlation <= 0:
        return np.diag(standard_deviations**2)
    labels = rng.integers(0, groups, count)
    covariance = np.zeros((count, count))
    for label in range(groups):
        ids = np.flatnonzero(labels == label)
        if len(ids):
            block = np.full((len(ids), len(ids)), correlation)
            np.fill_diagonal(block, 1.0)
            covariance[np.ix_(ids, ids)] = block * np.outer(standard_deviations[ids], standard_deviations[ids])
    covariance += np.eye(count) * 1e-12
    return covariance


def covariance_after_exact_measurement(covariance: np.ndarray, position: int) -> np.ndarray:
    variance = covariance[position, position]
    if variance <= 1e-18:
        result = covariance.copy()
        result[position, :] = 0.0
        result[:, position] = 0.0
        return result
    column = covariance[:, position:position + 1]
    result = covariance - column @ column.T / variance
    result[position, :] = 0.0
    result[:, position] = 0.0
    return (result + result.T) / 2


def condition_on_measurement(matrix: np.ndarray, truth: np.ndarray, candidate_indices: np.ndarray, covariance: np.ndarray, position: int) -> tuple[np.ndarray, np.ndarray]:
    updated = matrix.copy()
    variance = covariance[position, position]
    rows = candidate_indices[:, 0]
    cols = candidate_indices[:, 1]
    innovation = truth[rows[position], cols[position]] - updated[rows[position], cols[position]]
    if variance > 1e-18:
        updated[rows, cols] += covariance[:, position] * innovation / variance
    updated[rows[position], cols[position]] = truth[rows[position], cols[position]]
    return updated, covariance_after_exact_measurement(covariance, position)


def score_links(matrix: np.ndarray, baseline: np.ndarray, actions: np.ndarray, kind: str, weights: np.ndarray | None, strategy: str, candidate_indices: np.ndarray, covariance: np.ndarray, unmeasured: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scores = np.full(len(candidate_indices), -np.inf)
    if strategy == "random":
        scores[unmeasured] = rng.random(unmeasured.sum())
        return scores
    rows = candidate_indices[:, 0]
    cols = candidate_indices[:, 1]
    if strategy == "strongest":
        scores[unmeasured] = np.abs(matrix[rows[unmeasured], cols[unmeasured]])
        return scores
    inverse = inv(matrix)
    standard_deviations = np.sqrt(np.maximum(np.diag(covariance), 0))
    if strategy == "net_effect":
        raw = np.linalg.norm(inverse[:, rows], axis=0) * np.linalg.norm((inverse @ actions)[cols, :], axis=1) * standard_deviations
        scores[unmeasured] = raw[unmeasured]
        return scores
    best, values, predicted = choose(matrix, baseline, actions, kind, weights)
    if strategy == "decision":
        raw = np.zeros(len(candidate_indices))
        for alternative in range(actions.shape[1]):
            if alternative == best:
                continue
            derivative = derivative_gap(matrix, actions, predicted, kind, weights, best, alternative)
            vector = derivative[rows, cols]
            gap = max(abs(values[best] - values[alternative]), 1e-8)
            raw = np.maximum(raw, np.abs(vector) * standard_deviations / gap)
        scores[unmeasured] = raw[unmeasured]
        return scores
    if strategy == "rank_risk":
        raw = np.zeros(len(candidate_indices))
        active = np.flatnonzero(unmeasured)
        for alternative in range(actions.shape[1]):
            if alternative == best:
                continue
            derivative = derivative_gap(matrix, actions, predicted, kind, weights, best, alternative)
            vector = derivative[rows, cols]
            variance = float(vector @ covariance @ vector)
            gap = max(values[best] - values[alternative], 1e-10)
            if variance <= 1e-18:
                continue
            current = gaussian.cdf(gap / np.sqrt(variance))
            projected = covariance @ vector
            diagonal = np.diag(covariance)
            reduction = np.zeros(len(candidate_indices))
            valid = diagonal > 1e-18
            reduction[valid] = projected[valid] ** 2 / diagonal[valid]
            new_variance = np.maximum(variance - reduction, 1e-18)
            raw[active] += gaussian.cdf(gap / np.sqrt(new_variance[active])) - current
        scores[unmeasured] = raw[unmeasured]
        return scores
    raise ValueError(strategy)


def sample_matrix_error(truth: np.ndarray, candidate_indices: np.ndarray, covariance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    error = rng.multivariate_normal(np.zeros(len(candidate_indices)), covariance, check_valid="ignore")
    estimate = truth.copy()
    estimate[candidate_indices[:, 0], candidate_indices[:, 1]] += error
    for i in range(len(truth)):
        off = np.arange(len(truth)) != i
        total = np.abs(estimate[i, off]).sum()
        limit = 0.88 * abs(truth[i, i])
        if total > limit:
            estimate[i, off] *= limit / total
        estimate[i, i] = truth[i, i]
    return estimate


def simulate_measurement_case(seed: int, network: str, kind: str, species: int = 12, number_actions: int = 5, noise: float = 0.8, budgets: tuple[int, ...] = (0, 5, 10, 20), correlation: float = 0.0, heteroscedastic: bool = False, topology_known: bool = True, row_sum_bound: float = 0.65, action_error: float = 0.0, baseline_error: float = 0.0, diagonal_strength: float = 1.0) -> list[dict]:
    rng = rng_for(seed, 1)
    truth = make_matrix(species, network, rng, row_sum_bound=row_sum_bound, diagonal_strength=diagonal_strength)
    equilibrium = rng.uniform(0.7, 1.3, species)
    true_actions = make_actions(truth, equilibrium, number_actions, rng)
    model_actions = true_actions + action_error * np.std(true_actions[true_actions != 0]) * rng.normal(size=true_actions.shape) if action_error > 0 else true_actions.copy()
    observed_baseline = equilibrium + baseline_error * rng.normal(size=species)
    observed_baseline = np.maximum(observed_baseline, 0.15)
    weights = objective_weights(species, kind, rng)
    true_prediction = outcomes(truth, equilibrium, true_actions)
    true_values = np.array([utility(true_prediction[:, k], kind, weights) for k in range(number_actions)])
    true_best = int(true_values.argmax())
    off = ~np.eye(species, dtype=bool)
    present = (np.abs(truth) > 1e-12) & off
    candidate = present if topology_known else off
    candidate_indices = np.argwhere(candidate)
    link_strengths = np.abs(truth[candidate_indices[:, 0], candidate_indices[:, 1]])
    base_scale = np.sqrt(np.mean(link_strengths[link_strengths > 0] ** 2))
    if heteroscedastic:
        standard_deviations = noise * base_scale * np.exp(rng.normal(0, 0.55, len(candidate_indices)))
    else:
        standard_deviations = np.full(len(candidate_indices), noise * base_scale)
    if not topology_known:
        absent = link_strengths <= 1e-12
        standard_deviations[absent] = noise * base_scale * 0.75
    covariance = make_covariance(candidate_indices, standard_deviations, rng, correlation=correlation)
    estimate = sample_matrix_error(truth, candidate_indices, covariance, rng)
    results = []
    maximum = min(max(budgets), len(candidate_indices))
    for strategy_index, strategy in enumerate(STRATEGIES):
        current = estimate.copy()
        current_covariance = covariance.copy()
        unmeasured = np.ones(len(candidate_indices), dtype=bool)
        strategy_rng = rng_for(seed, 100 + strategy_index)
        for budget in range(maximum + 1):
            if budget in budgets:
                selected, _, predicted = choose(current, observed_baseline, model_actions, kind, weights)
                results.append({"seed": seed, "network": network, "utility": kind, "strategy": strategy, "budget": budget, "correct": int(selected == true_best), "regret": float(true_values[true_best] - true_values[selected]), "matrix_rmse": float(np.sqrt(np.mean((current[candidate] - truth[candidate]) ** 2))), "response_rmse": float(np.sqrt(np.mean((predicted - true_prediction) ** 2))), "condition_number": float(cond(truth)), "correlation": correlation, "heteroscedastic": int(heteroscedastic), "topology_known": int(topology_known), "action_error": action_error, "baseline_error": baseline_error})
            if budget == maximum:
                break
            scores = score_links(current, observed_baseline, model_actions, kind, weights, strategy, candidate_indices, current_covariance, unmeasured, strategy_rng)
            position = int(np.argmax(scores))
            current, current_covariance = condition_on_measurement(current, truth, candidate_indices, current_covariance, position)
            unmeasured[position] = False
    return results


def run_measurement_experiment(seed: int, replicates: int, **kwargs) -> pd.DataFrame:
    rows = []
    case = 0
    for network in NETWORKS:
        for kind in UTILITIES:
            for replicate in range(replicates):
                rows.extend(simulate_measurement_case(seed + case, network, kind, **kwargs))
                case += 1
    return pd.DataFrame(rows)


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return centre - half, centre + half


def summarize_measurement(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    for (strategy, budget), group in raw.groupby(["strategy", "budget"], sort=False):
        lower, upper = wilson(int(group.correct.sum()), len(group))
        records.append({"strategy": strategy, "budget": budget, "accuracy": group.correct.mean(), "accuracy_low": lower, "accuracy_high": upper, "mean_regret": group.regret.mean(), "matrix_rmse": group.matrix_rmse.mean(), "response_rmse": group.response_rmse.mean(), "n": len(group)})
    summary = pd.DataFrame(records)
    paired = []
    for budget in sorted(raw.budget.unique()):
        subset = raw[raw.budget == budget]
        pivot = subset.pivot_table(index=["seed", "network", "utility"], columns="strategy", values="correct", aggfunc="first")
        if "decision" in pivot and "strongest" in pivot:
            decision_only = int(((pivot.decision == 1) & (pivot.strongest == 0)).sum())
            strongest_only = int(((pivot.decision == 0) & (pivot.strongest == 1)).sum())
            discordant = decision_only + strongest_only
            paired.append({"budget": budget, "decision_only_correct": decision_only, "strongest_only_correct": strongest_only, "discordant": discordant})
    return summary, pd.DataFrame(paired)


def relevance_experiment(seed: int, replicates: int, species: int = 12) -> pd.DataFrame:
    rows = []
    for case in range(replicates):
        rng = rng_for(seed, case)
        network = NETWORKS[case % len(NETWORKS)]
        kind = UTILITIES[case % len(UTILITIES)]
        matrix = make_matrix(species, network, rng)
        baseline = rng.uniform(0.7, 1.3, species)
        actions = make_actions(matrix, baseline, 5, rng)
        weights = objective_weights(species, kind, rng)
        best, values, predicted = choose(matrix, baseline, actions, kind, weights)
        alternative = int(np.argsort(values)[-2])
        derivative = derivative_gap(matrix, actions, predicted, kind, weights, best, alternative)
        candidate = (np.abs(matrix) > 1e-12) & ~np.eye(species, dtype=bool)
        strength = np.abs(matrix[candidate])
        relevance = np.abs(derivative[candidate])
        rho = spearmanr(strength, relevance).statistic
        ranking = pd.Series(strength).rank(pct=True).to_numpy()
        most_relevant_percentile = float(ranking[int(np.argmax(relevance))])
        k = min(10, len(strength))
        strongest = set(np.argpartition(strength, -k)[-k:])
        relevant = set(np.argpartition(relevance, -k)[-k:])
        overlap = len(strongest & relevant) / k
        expected = k / len(strength)
        rows.append({"seed": seed + case, "network": network, "utility": kind, "rho": rho, "most_relevant_strength_percentile": most_relevant_percentile, "top10_overlap": overlap, "expected_overlap": expected, "links": len(strength)})
    return pd.DataFrame(rows)


def stable_equilibria(matrix: np.ndarray, equilibria: np.ndarray, margin: float = 1e-4) -> bool:
    values = equilibria if equilibria.ndim == 2 else equilibria[:, None]
    for column in range(values.shape[1]):
        equilibrium = values[:, column]
        if np.any(equilibrium <= 0) or np.any(~np.isfinite(equilibrium)):
            return False
        eigenvalues = np.linalg.eigvals(np.diag(equilibrium) @ matrix)
        if np.max(eigenvalues.real) >= -margin:
            return False
    return True


def exact_equivalence(seed: int, species: int = 12, actions_count: int = 4, objectives_count: int = 2) -> dict:
    rng = rng_for(seed, 11)
    matrix = make_matrix(species, "modular_mixed", rng)
    baseline = rng.uniform(0.7, 1.3, species)
    actions = make_actions(matrix, baseline, actions_count, rng, rank=2)
    inverse = inv(matrix)
    original_outcomes = baseline[:, None] - inverse @ actions
    action_basis, _ = np.linalg.qr(actions)
    rank = np.linalg.matrix_rank(actions)
    projector = np.eye(species) - action_basis[:, :rank] @ action_basis[:, :rank].T
    best_intervention = None
    for attempt in range(12000):
        scale = rng.uniform(0.025, 0.22)
        candidate_inverse = inverse + scale * rng.normal(size=(species, species)) @ projector
        try:
            candidate_matrix = inv(candidate_inverse)
        except np.linalg.LinAlgError:
            continue
        candidate_outcomes = baseline[:, None] - candidate_inverse @ actions
        difference = norm(matrix - candidate_matrix) / norm(matrix)
        response_error = norm((inverse - candidate_inverse) @ actions) / max(norm(inverse @ actions), 1e-12)
        if not 0.35 <= difference <= 1.25 or response_error > 1e-11:
            continue
        if not stable_equilibria(candidate_matrix, np.column_stack((baseline, candidate_outcomes))):
            continue
        score = abs(difference - 0.65)
        if best_intervention is None or score < best_intervention[0]:
            best_intervention = (score, difference, candidate_matrix, candidate_inverse, response_error)
    if best_intervention is None:
        raise RuntimeError("Unable to construct a stable intervention-equivalent model")
    _, matrix_difference, matrix_tilde, inverse_tilde, response_error = best_intervention
    new_actions = make_actions(matrix, baseline, actions_count, rng, rank=actions_count)
    for _ in range(200):
        new_original = baseline[:, None] - inverse @ new_actions
        new_tilde = baseline[:, None] - inverse_tilde @ new_actions
        if stable_equilibria(matrix, np.column_stack((baseline, new_original))) and stable_equilibria(matrix_tilde, np.column_stack((baseline, new_tilde))):
            break
        new_actions *= 0.8
    new_response_error = norm((inverse - inverse_tilde) @ new_actions) / max(norm(inverse @ new_actions), 1e-12)
    objectives = rng.normal(size=(species, objectives_count))
    left_null_basis = np.linalg.svd(objectives.T, full_matrices=True)[2][objectives_count:].T
    best_objective = None
    for attempt in range(12000):
        scale = rng.uniform(0.025, 0.22)
        candidate_inverse = inverse + scale * left_null_basis @ rng.normal(size=(left_null_basis.shape[1], species))
        try:
            candidate_matrix = inv(candidate_inverse)
        except np.linalg.LinAlgError:
            continue
        candidate_outcomes = baseline[:, None] - candidate_inverse @ actions
        difference = norm(matrix - candidate_matrix) / norm(matrix)
        objective_error = norm(objectives.T @ (inverse - candidate_inverse) @ actions) / max(norm(objectives.T @ inverse @ actions), 1e-12)
        abundance_error = norm((inverse - candidate_inverse) @ actions) / max(norm(inverse @ actions), 1e-12)
        if not 0.35 <= difference <= 1.25 or objective_error > 1e-11 or abundance_error < 0.25:
            continue
        if not stable_equilibria(candidate_matrix, np.column_stack((baseline, candidate_outcomes))):
            continue
        score = abs(difference - 0.65) + abs(abundance_error - 0.55)
        if best_objective is None or score < best_objective[0]:
            best_objective = (score, abundance_error, difference, candidate_matrix, candidate_inverse, objective_error)
    if best_objective is None:
        raise RuntimeError("Unable to construct a stable objective-equivalent model")
    _, abundance_error, objective_matrix_difference, matrix_objective, inverse_objective, objective_error = best_objective
    original_margin = float(-np.max(np.linalg.eigvals(np.diag(baseline) @ matrix).real))
    intervention_margin = float(-np.max(np.linalg.eigvals(np.diag(baseline) @ matrix_tilde).real))
    objective_margin = float(-np.max(np.linalg.eigvals(np.diag(baseline) @ matrix_objective).real))
    return {"intervention_equivalence": {"relative_matrix_difference": float(matrix_difference), "relative_original_action_response_error": float(response_error), "relative_new_action_response_error": float(new_response_error), "baseline_stability_margin_original": original_margin, "baseline_stability_margin_equivalent": intervention_margin}, "objective_equivalence": {"relative_matrix_difference": float(objective_matrix_difference), "relative_abundance_response_error": float(abundance_error), "relative_objective_error": float(objective_error), "baseline_stability_margin_original": original_margin, "baseline_stability_margin_equivalent": objective_margin}}

def nonlinear_equilibrium(matrix: np.ndarray, r: np.ndarray, h: np.ndarray, initial: np.ndarray) -> np.ndarray | None:
    def function(values: np.ndarray) -> np.ndarray:
        return r - values + matrix @ (values / (1 + h * values))
    solution = root(function, initial, method="hybr")
    if not solution.success or np.any(solution.x <= 0) or np.any(~np.isfinite(solution.x)):
        return None
    return solution.x


def nonlinear_experiment(seed: int, replicates: int, magnitudes: tuple[float, ...] = (0.2, 0.5, 1.0, 1.5), species: int = 10) -> pd.DataFrame:
    rows = []
    for case in range(replicates):
        rng = rng_for(seed, case)
        matrix = make_matrix(species, NETWORKS[case % len(NETWORKS)], rng, row_sum_bound=0.45)
        baseline = rng.uniform(0.6, 1.2, species)
        h = rng.uniform(0.4, 1.2, species)
        r = baseline - matrix @ (baseline / (1 + h * baseline))
        diagonal = 1 / (1 + h * baseline) ** 2
        jacobian = -np.eye(species) + matrix @ np.diag(diagonal)
        base_actions = make_actions(jacobian, baseline, 5, rng, magnitude=0.18)
        weights = objective_weights(species, "target", rng)
        for magnitude in magnitudes:
            actions = base_actions * magnitude
            local = baseline[:, None] - solve(jacobian, actions)
            exact = np.full_like(local, np.nan)
            valid = True
            for k in range(actions.shape[1]):
                result = nonlinear_equilibrium(matrix, r + actions[:, k], h, baseline)
                if result is None:
                    valid = False
                    break
                exact[:, k] = result
            if not valid:
                continue
            local_values = np.array([utility(local[:, k], "target", weights) for k in range(actions.shape[1])])
            exact_values = np.array([utility(exact[:, k], "target", weights) for k in range(actions.shape[1])])
            rows.append({"seed": seed + case, "magnitude": magnitude, "correct": int(local_values.argmax() == exact_values.argmax()), "relative_rmse": float(np.sqrt(np.mean((local - exact) ** 2)) / np.mean(exact)), "maximum_relative_error": float(np.max(np.abs(local - exact) / exact))})
    return pd.DataFrame(rows)


def interaction_change_experiment(seed: int, replicates: int, change_magnitudes: tuple[float, ...] = (0.0, 0.1, 0.3, 0.6, 1.0), species: int = 12) -> pd.DataFrame:
    rows = []
    for case in range(replicates):
        rng = rng_for(seed, case)
        matrix = make_matrix(species, NETWORKS[case % len(NETWORKS)], rng, row_sum_bound=0.55)
        baseline = rng.uniform(0.7, 1.3, species)
        r = -matrix @ baseline
        direct = make_actions(matrix, baseline, 5, rng, magnitude=0.08)
        deltas = []
        for k in range(direct.shape[1]):
            delta = rng.normal(size=(species, species))
            np.fill_diagonal(delta, 0)
            delta *= (np.abs(matrix) > 1e-12)
            scale = np.sqrt(np.mean(delta[delta != 0] ** 2)) if np.any(delta != 0) else 1
            deltas.append(delta / scale)
        weights = objective_weights(species, "target", rng)
        for magnitude in change_magnitudes:
            exact = np.zeros((species, direct.shape[1]))
            direct_only = baseline[:, None] - solve(matrix, direct)
            full_first = np.zeros_like(exact)
            valid = True
            for k, delta_raw in enumerate(deltas):
                delta = magnitude * 0.025 * delta_raw
                changed = matrix + delta
                try:
                    exact[:, k] = -solve(changed, r + direct[:, k])
                    full_first[:, k] = baseline - solve(matrix, direct[:, k] + delta @ baseline)
                except np.linalg.LinAlgError:
                    valid = False
                    break
            if not valid or exact.min() <= 0:
                continue
            exact_values = np.array([utility(exact[:, k], "target", weights) for k in range(direct.shape[1])])
            direct_values = np.array([utility(direct_only[:, k], "target", weights) for k in range(direct.shape[1])])
            full_values = np.array([utility(full_first[:, k], "target", weights) for k in range(direct.shape[1])])
            rows.append({"seed": seed + case, "change_magnitude": magnitude, "direct_correct": int(direct_values.argmax() == exact_values.argmax()), "full_correct": int(full_values.argmax() == exact_values.argmax()), "direct_rmse": float(np.sqrt(np.mean((direct_only - exact) ** 2))), "full_rmse": float(np.sqrt(np.mean((full_first - exact) ** 2)))})
    return pd.DataFrame(rows)


def shift_experiment(seed: int, replicates: int, shift_type: str, budgets: tuple[int, ...] = (0, 5, 10, 20), species: int = 12) -> pd.DataFrame:
    rows = []
    for case in range(replicates):
        rng = rng_for(seed, case)
        matrix = make_matrix(species, NETWORKS[case % len(NETWORKS)], rng)
        baseline = rng.uniform(0.7, 1.3, species)
        actions_a = make_actions(matrix, baseline, 5, rng)
        actions_b = make_actions(matrix, baseline, 5, rng)
        focal_a = rng.choice(species, size=max(1, species // 5), replace=False)
        remaining = np.setdiff1d(np.arange(species), focal_a)
        focal_b = rng.choice(remaining, size=min(len(focal_a), len(remaining)), replace=False)
        weights_a = objective_weights(species, "target", rng, focal_a)
        weights_b = objective_weights(species, "target", rng, focal_b)
        if shift_type == "action":
            selection_actions, evaluation_actions, selection_weights, evaluation_weights = actions_a, actions_b, weights_a, weights_a
        else:
            selection_actions, evaluation_actions, selection_weights, evaluation_weights = actions_a, actions_a, weights_a, weights_b
        truth_prediction = outcomes(matrix, baseline, evaluation_actions)
        truth_values = np.array([utility(truth_prediction[:, k], "target", evaluation_weights) for k in range(evaluation_actions.shape[1])])
        true_best = int(truth_values.argmax())
        candidate = (np.abs(matrix) > 1e-12) & ~np.eye(species, dtype=bool)
        indices = np.argwhere(candidate)
        scale = np.sqrt(np.mean(matrix[candidate] ** 2))
        covariance = np.diag(np.full(len(indices), (0.8 * scale) ** 2))
        estimate = sample_matrix_error(matrix, indices, covariance, rng)
        for selector in ("matched", "transferred", "strongest"):
            current = estimate.copy()
            current_covariance = covariance.copy()
            unmeasured = np.ones(len(indices), dtype=bool)
            strategy_rng = rng_for(seed, case, {"matched": 1, "transferred": 2, "strongest": 3}[selector])
            for budget in range(max(budgets) + 1):
                if budget in budgets:
                    selected, _, _ = choose(current, baseline, evaluation_actions, "target", evaluation_weights)
                    rows.append({"seed": seed + case, "shift_type": shift_type, "selector": selector, "budget": budget, "correct": int(selected == true_best), "regret": float(truth_values[true_best] - truth_values[selected])})
                if budget == max(budgets):
                    break
                if selector == "matched":
                    score_actions, score_weights, strategy = evaluation_actions, evaluation_weights, "decision"
                elif selector == "transferred":
                    score_actions, score_weights, strategy = selection_actions, selection_weights, "decision"
                else:
                    score_actions, score_weights, strategy = evaluation_actions, evaluation_weights, "strongest"
                scores = score_links(current, baseline, score_actions, "target", score_weights, strategy, indices, current_covariance, unmeasured, strategy_rng)
                position = int(np.argmax(scores))
                current, current_covariance = condition_on_measurement(current, matrix, indices, current_covariance, position)
                unmeasured[position] = False
    return pd.DataFrame(rows)


def calibration_experiment(seed: int, replicates: int, draws: int, species: int = 12, noise: float = 0.35) -> pd.DataFrame:
    rows = []
    for case in range(replicates):
        rng = rng_for(seed, case)
        network = NETWORKS[case % len(NETWORKS)]
        kind = UTILITIES[case % len(UTILITIES)]
        matrix = make_matrix(species, network, rng)
        baseline = rng.uniform(0.7, 1.3, species)
        actions = make_actions(matrix, baseline, 5, rng)
        weights = objective_weights(species, kind, rng)
        best, values, predicted = choose(matrix, baseline, actions, kind, weights)
        alternative = int(np.argsort(values)[-2])
        candidate = (np.abs(matrix) > 1e-12) & ~np.eye(species, dtype=bool)
        indices = np.argwhere(candidate)
        scale = np.sqrt(np.mean(matrix[candidate] ** 2))
        standard_deviations = noise * scale * np.exp(rng.normal(0, 0.35, len(indices)))
        derivative = derivative_gap(matrix, actions, predicted, kind, weights, best, alternative)
        vector = derivative[indices[:, 0], indices[:, 1]]
        variance = float(np.sum((vector * standard_deviations) ** 2))
        gap = float(values[best] - values[alternative])
        predicted_probability = 1.0 if variance <= 1e-18 else float(gaussian.cdf(gap / np.sqrt(variance)))
        successes = 0
        valid = 0
        attempts = 0
        while valid < draws and attempts < draws * 20:
            attempts += 1
            sampled = matrix.copy()
            sampled[indices[:, 0], indices[:, 1]] += rng.normal(size=len(indices)) * standard_deviations
            if not np.isfinite(cond(sampled)) or cond(sampled) > 1e5:
                continue
            try:
                sampled_prediction = outcomes(sampled, baseline, actions[:, [best, alternative]])
            except np.linalg.LinAlgError:
                continue
            if np.any(sampled_prediction <= 0) or np.any(~np.isfinite(sampled_prediction)):
                continue
            sampled_best = utility(sampled_prediction[:, 0], kind, weights)
            sampled_alternative = utility(sampled_prediction[:, 1], kind, weights)
            successes += int(sampled_best > sampled_alternative)
            valid += 1
        if valid:
            rows.append({"seed": seed + case, "network": network, "utility": kind, "predicted_probability": predicted_probability, "observed_probability": successes / valid, "valid_draws": valid, "gap": gap, "variance": variance})
    return pd.DataFrame(rows)


def make_conditioned_matrix(species: int, target_condition: float, rng: np.random.Generator) -> np.ndarray:
    basis, _ = np.linalg.qr(rng.normal(size=(species, species)))
    eigenvalues = np.geomspace(1.0 / target_condition, 1.0, species)
    matrix = -basis @ np.diag(eigenvalues) @ basis.T
    matrix /= np.mean(-np.diag(matrix))
    return matrix


def ill_conditioning_experiment(seed: int, replicates: int, condition_targets: tuple[float, ...] = (2.0, 10.0, 50.0, 200.0), budgets: tuple[int, ...] = (0, 10, 20), species: int = 12, noise: float = 0.35) -> pd.DataFrame:
    rows = []
    for condition_index, target_condition in enumerate(condition_targets):
        for replicate in range(replicates):
            case_seed = seed + condition_index * 100000 + replicate
            rng = rng_for(case_seed, 1)
            truth = make_conditioned_matrix(species, target_condition, rng)
            baseline = rng.uniform(0.7, 1.3, species)
            actions = make_actions(truth, baseline, 5, rng, magnitude=0.08)
            weights = objective_weights(species, "target", rng)
            truth_prediction = outcomes(truth, baseline, actions)
            truth_values = np.array([utility(truth_prediction[:, k], "target", weights) for k in range(actions.shape[1])])
            true_best = int(truth_values.argmax())
            candidate = ~np.eye(species, dtype=bool)
            indices = np.argwhere(candidate)
            scale = np.sqrt(np.mean(truth[candidate] ** 2))
            standard_deviations = np.full(len(indices), noise * scale)
            covariance = np.diag(standard_deviations ** 2)
            error = rng.normal(size=len(indices)) * standard_deviations
            estimate = truth.copy()
            shrinkage = 1.0
            while shrinkage > 1e-5:
                estimate = truth.copy()
                estimate[indices[:, 0], indices[:, 1]] += shrinkage * error
                try:
                    prediction = outcomes(estimate, baseline, actions)
                    if cond(estimate) < 1e6 and prediction.min() > 0.05:
                        break
                except np.linalg.LinAlgError:
                    shrinkage *= 0.8
                    continue
                shrinkage *= 0.8
            covariance *= shrinkage ** 2
            maximum = min(max(budgets), len(indices))
            for strategy_index, strategy in enumerate(STRATEGIES):
                current = estimate.copy()
                current_covariance = covariance.copy()
                unmeasured = np.ones(len(indices), dtype=bool)
                strategy_rng = rng_for(case_seed, 100 + strategy_index)
                for budget in range(maximum + 1):
                    if budget in budgets:
                        selected, _, _ = choose(current, baseline, actions, "target", weights)
                        rows.append({"seed": case_seed, "target_condition": target_condition, "realized_condition": float(cond(truth)), "strategy": strategy, "budget": budget, "correct": int(selected == true_best), "regret": float(truth_values[true_best] - truth_values[selected]), "shrinkage": shrinkage})
                    if budget == maximum:
                        break
                    scores = score_links(current, baseline, actions, "target", weights, strategy, indices, current_covariance, unmeasured, strategy_rng)
                    position = int(np.argmax(scores))
                    current, current_covariance = condition_on_measurement(current, truth, indices, current_covariance, position)
                    unmeasured[position] = False
    return pd.DataFrame(rows)


def conditioning_experiment(seed: int, replicates: int, diagonal_strengths: tuple[float, ...] = (1.0, 0.80, 0.70, 0.66), species: int = 12) -> pd.DataFrame:
    frames = []
    for index, diagonal_strength in enumerate(diagonal_strengths):
        frame = run_measurement_experiment(seed + index * 100000, replicates, species=species, budgets=(0, 10), row_sum_bound=0.95, diagonal_strength=diagonal_strength)
        frame["diagonal_strength"] = diagonal_strength
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def profile_values(profile: str) -> dict:
    if profile == "quick":
        return {"core": 2, "robust": 1, "relevance": 80, "nonlinear": 30, "change": 60, "shift": 30, "conditioning": 1, "calibration": 20, "calibration_draws": 50, "ill_conditioning": 4}
    return {"core": 20, "robust": 10, "relevance": 3000, "nonlinear": 600, "change": 1800, "shift": 120, "conditioning": 10, "calibration": 240, "calibration_draws": 250, "ill_conditioning": 30}


def save_figure_accuracy(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for strategy in STRATEGIES:
        subset = summary[summary.strategy == strategy].sort_values("budget")
        ax.plot(subset.budget, subset.accuracy, marker="o", label=strategy.replace("_", " "))
    ax.set_xlabel("Interactions measured")
    ax.set_ylabel("Probability of selecting the optimal intervention")
    ax.set_ylim(0.5, 1.01)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=350)
    plt.close(fig)


def save_figure_relevance(raw: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.hist(raw.rho.dropna(), bins=35)
    ax.axvline(raw.rho.mean(), linestyle="--")
    ax.set_xlabel("Spearman correlation between interaction strength and decision relevance")
    ax.set_ylabel("Communities")
    fig.tight_layout()
    fig.savefig(path, dpi=350)
    plt.close(fig)


def save_figure_change(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.plot(summary.change_magnitude, summary.direct_accuracy, marker="o", label="Direct pathway only")
    ax.plot(summary.change_magnitude, summary.full_accuracy, marker="o", label="Direct and interaction-mediated pathways")
    ax.set_xlabel("Magnitude of intervention-induced interaction change")
    ax.set_ylabel("Probability of selecting the optimal intervention")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=350)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("quick", "manuscript"), default="manuscript")
    parser.add_argument("--seed", type=int, default=510001)
    parser.add_argument("--outdir", type=Path, default=Path("oikos_results"))
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    values = profile_values(args.profile)
    equivalence = exact_equivalence(args.seed)
    with open(args.outdir / "exact_equivalence.json", "w", encoding="utf-8") as handle:
        json.dump(equivalence, handle, indent=2)
    core = run_measurement_experiment(args.seed + 1000, values["core"])
    core.to_csv(args.outdir / "core_raw.csv", index=False)
    core_summary, core_paired = summarize_measurement(core)
    core_summary.to_csv(args.outdir / "core_summary.csv", index=False)
    core_paired.to_csv(args.outdir / "core_paired_tests.csv", index=False)
    robust_frames = []
    specifications = [
        ("correlated", {"correlation": 0.45, "heteroscedastic": True}),
        ("unknown_topology", {"topology_known": False, "heteroscedastic": True}),
        ("baseline_error", {"baseline_error": 0.08, "heteroscedastic": True}),
        ("action_error", {"action_error": 0.45, "heteroscedastic": True}),
    ]
    for index, (name, kwargs) in enumerate(specifications):
        frame = run_measurement_experiment(args.seed + 200000 + index * 10000, values["robust"], budgets=(0, 10, 20), **kwargs)
        frame["scenario"] = name
        robust_frames.append(frame)
    robust = pd.concat(robust_frames, ignore_index=True)
    robust.to_csv(args.outdir / "robustness_raw.csv", index=False)
    robust.groupby(["scenario", "strategy", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), matrix_rmse=("matrix_rmse", "mean"), response_rmse=("response_rmse", "mean"), n=("correct", "size")).reset_index().to_csv(args.outdir / "robustness_summary.csv", index=False)
    relevance = relevance_experiment(args.seed + 300000, values["relevance"])
    relevance.to_csv(args.outdir / "interaction_relevance.csv", index=False)
    nonlinear = nonlinear_experiment(args.seed + 400000, values["nonlinear"])
    nonlinear.to_csv(args.outdir / "nonlinear_raw.csv", index=False)
    nonlinear_summary = nonlinear.groupby("magnitude").agg(accuracy=("correct", "mean"), median_relative_rmse=("relative_rmse", "median"), median_maximum_relative_error=("maximum_relative_error", "median"), n=("correct", "size")).reset_index()
    nonlinear_summary.to_csv(args.outdir / "nonlinear_summary.csv", index=False)
    changes = interaction_change_experiment(args.seed + 500000, values["change"])
    changes.to_csv(args.outdir / "interaction_change_raw.csv", index=False)
    change_summary = changes.groupby("change_magnitude").agg(direct_accuracy=("direct_correct", "mean"), full_accuracy=("full_correct", "mean"), direct_rmse=("direct_rmse", "mean"), full_rmse=("full_rmse", "mean"), n=("direct_correct", "size")).reset_index()
    change_summary.to_csv(args.outdir / "interaction_change_summary.csv", index=False)
    action_shift = shift_experiment(args.seed + 600000, values["shift"], "action")
    objective_shift = shift_experiment(args.seed + 700000, values["shift"], "objective")
    shifts = pd.concat([action_shift, objective_shift], ignore_index=True)
    shifts.to_csv(args.outdir / "specificity_raw.csv", index=False)
    shifts.groupby(["shift_type", "selector", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), n=("correct", "size")).reset_index().to_csv(args.outdir / "specificity_summary.csv", index=False)
    conditioning = conditioning_experiment(args.seed + 800000, values["conditioning"])
    conditioning.to_csv(args.outdir / "conditioning_raw.csv", index=False)
    conditioning_summary = conditioning.groupby(["diagonal_strength", "strategy", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), median_condition=("condition_number", "median"), maximum_condition=("condition_number", "max"), n=("correct", "size")).reset_index()
    conditioning_summary.to_csv(args.outdir / "conditioning_summary.csv", index=False)
    calibration = calibration_experiment(args.seed + 900000, values["calibration"], values["calibration_draws"])
    calibration.to_csv(args.outdir / "ranking_probability_calibration.csv", index=False)
    calibration_summary = {"correlation": float(calibration[["predicted_probability", "observed_probability"]].corr().iloc[0, 1]), "mean_absolute_error": float(np.mean(np.abs(calibration.predicted_probability - calibration.observed_probability))), "mean_predicted_probability": float(calibration.predicted_probability.mean()), "mean_observed_probability": float(calibration.observed_probability.mean()), "n": int(len(calibration))}
    with open(args.outdir / "ranking_probability_calibration_summary.json", "w", encoding="utf-8") as handle:
        json.dump(calibration_summary, handle, indent=2)
    ill_conditioning = ill_conditioning_experiment(args.seed + 1000000, values["ill_conditioning"])
    ill_conditioning.to_csv(args.outdir / "ill_conditioning_raw.csv", index=False)
    ill_conditioning_summary = ill_conditioning.groupby(["target_condition", "strategy", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), median_realized_condition=("realized_condition", "median"), median_shrinkage=("shrinkage", "median"), n=("correct", "size")).reset_index()
    ill_conditioning_summary.to_csv(args.outdir / "ill_conditioning_summary.csv", index=False)
    core.groupby(["network", "strategy", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), n=("correct", "size")).reset_index().to_csv(args.outdir / "core_by_network.csv", index=False)
    core.groupby(["utility", "strategy", "budget"]).agg(accuracy=("correct", "mean"), regret=("regret", "mean"), n=("correct", "size")).reset_index().to_csv(args.outdir / "core_by_objective.csv", index=False)
    save_figure_accuracy(core_summary, args.outdir / "figure_selection_accuracy.png")
    save_figure_relevance(relevance, args.outdir / "figure_strength_relevance.png")
    save_figure_change(change_summary, args.outdir / "figure_interaction_change.png")
    key = {
        "profile": args.profile,
        "exact_equivalence": equivalence,
        "core": core_summary.to_dict(orient="records"),
        "paired": core_paired.to_dict(orient="records"),
        "relevance": {"mean_spearman": float(relevance.rho.mean()), "median_spearman": float(relevance.rho.median()), "mean_most_relevant_strength_percentile": float(relevance.most_relevant_strength_percentile.mean()), "mean_top10_overlap": float(relevance.top10_overlap.mean()), "mean_expected_overlap": float(relevance.expected_overlap.mean())},
        "nonlinear": nonlinear_summary.to_dict(orient="records"),
        "interaction_change": change_summary.to_dict(orient="records"),
        "ranking_probability_calibration": calibration_summary,
        "ill_conditioning": ill_conditioning_summary.to_dict(orient="records"),
        "repository": REPOSITORY,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform()},
    }
    with open(args.outdir / "key_results.json", "w", encoding="utf-8") as handle:
        json.dump(key, handle, indent=2)
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    main()
