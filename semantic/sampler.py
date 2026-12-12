"""Two-stage stratified sampling of readable sessions and eligible work episodes."""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .context_builder import _is_metadata_only_turn
from .candidates import build_candidate_checks
from .l3_judge import decision_point_id, group_candidates_by_decision
from .schemas import CHECKS, DIMENSIONS

SAMPLING_DESIGN_VERSION = 5
DEFAULT_MAX_SESSIONS = 140
DEFAULT_MAX_DECISIONS = 555
DEFAULT_MAX_EPISODES: int | None = None
# Multipliers from the frozen month × depth replay, not scoring weights.
DEPTH_ALLOCATION_WEIGHTS = {"1-2": 1.0, "3-6": 2.0, "7-20": 2 ** 1.75, "21+": 2 ** 2.5}


def depth_bucket_for_session(session: dict) -> str:
    """Bucket a canonical session by turn depth (aligned to empirical check density)."""
    turns = session.get("turns") or []
    n = int(session.get("human_turn_count") or len(turns))
    if n <= 2:
        return "1-2"
    if n <= 6:
        return "3-6"
    if n <= 20:
        return "7-20"
    return "21+"


def month_bucket_for_session(session: dict) -> str:
    ts = str(session.get("started_at") or session.get("first_message_at") or "").strip()
    if len(ts) >= 7 and ts[4] == "-" and ts[:4].isdigit() and ts[5:7].isdigit():
        return ts[:7]
    return "unknown"


def is_scorable_session(session: dict) -> tuple[bool, str | None]:
    """Return `(True, None)` if session has at least one non-noise, text-readable turn."""
    if session.get("is_system_noise") is True:
        return False, "system_noise"
    turns = session.get("turns") or []
    if not turns:
        return False, "empty_turns"
    # Older exports may mark only the entire session instead of each turn.
    # The L2 projection hides every turn of these sessions.
    has_readable = session.get("text_observed") is not False and any(not _is_metadata_only_turn(t) for t in turns)
    if not has_readable:
        return False, "metadata_only"
    return True, None


def compute_snapshot_gap_stats(sessions: list[dict]) -> dict[str, Any]:
    """Compute true full-snapshot evidence gap ratio across all non-noise sessions."""
    total_turns = 0
    gap_turns = 0
    non_noise_sessions = 0
    for s in sessions:
        if s.get("is_system_noise") is True:
            continue
        non_noise_sessions += 1
        for t in s.get("turns") or []:
            total_turns += 1
            if s.get("text_observed") is False or _is_metadata_only_turn(t):
                gap_turns += 1
    gap_ratio = (gap_turns / total_turns) if total_turns > 0 else 0.0
    return {
        "non_noise_sessions": non_noise_sessions,
        "total_turns": total_turns,
        "gap_turns": gap_turns,
        "gap_ratio": gap_ratio,
    }


def _rank(salt: str, identity: str) -> bytes:
    return hashlib.sha256(f"{salt}|{identity}".encode()).digest()


def _pool_small_cells(cells, quota):
    if len(cells) <= quota:
        return cells
    # Preserve large cells and combine smaller cells up to roughly one draw's
    # population so all members can still be sampled.
    target_size = (sum(map(len, cells.values())) + quota - 1) // quota
    combined, buffer = {}, []
    for key in sorted(cells):
        if len(cells[key]) >= target_size:
            combined[("cell", *key)] = cells[key]
            continue
        buffer.extend(cells[key])
        if len(buffer) >= target_size:
            combined[("pool", str(len(combined)))] = buffer
            buffer = []
    if buffer:
        combined[("pool", str(len(combined)))] = buffer
    return combined


def _proportional_quotas(sizes, quota):
    """Apportion by population, with at least one place in each cell."""
    remaining_total = sum(sizes.values())
    remaining_quota = min(quota, remaining_total)
    alloc = {}
    live = dict(sizes)
    while live:
        # Fix cells whose ideal proportional quota would be below the one-seat
        # floor. Redistribute only the remaining quota across the other cells.
        small = [k for k, n in live.items() if n * remaining_quota <= remaining_total]
        if not small:
            break
        for k in small:
            alloc[k] = 1
            remaining_total -= live.pop(k)
            remaining_quota -= 1
    if live:
        floors = {k: n * remaining_quota // remaining_total for k, n in live.items()}
        order = sorted(live, key=lambda k: (-(live[k] * remaining_quota % remaining_total), k))
        for k in order[:remaining_quota - sum(floors.values())]:
            floors[k] += 1
        alloc.update(floors)
    return alloc


def _draw_with_quotas(cells, alloc, *, identity, seed, d5_cues=None):
    picked, weights, design = [], {}, []
    for key in sorted(cells):
        n, q = len(cells[key]), alloc[key]
        ordered = sorted(cells[key], key=lambda x: (_rank(seed, identity(x)), identity(x)))
        chosen = ordered[:q]
        row = {"cell": list(key), "population": n, "selected": q, "probability": q / n}
        if d5_cues is not None:
            # Coverage diagnostics only. The selection is already final.
            row.update(d5_cue_population=sum(identity(x) in d5_cues for x in ordered),
                       d5_cue_selected=sum(identity(x) in d5_cues for x in chosen))
        picked.extend(chosen)
        weights.update({identity(x): n / q for x in chosen})
        design.append(row)
    return picked, weights, design


def _draw_cells(cells, quota, *, identity, seed):
    """Draw proportionally with positive inclusion probability for every cell."""
    if not cells:
        return [], {}, []
    if quota <= 0:
        raise ValueError("Sampling quota must be positive")
    cells = _pool_small_cells(cells, quota)
    alloc = _proportional_quotas({key: len(cell) for key, cell in cells.items()}, quota)
    return _draw_with_quotas(cells, alloc, identity=identity, seed=seed)


def _weighted_depth_quotas(sizes: list[int], masses: list[float], quota: int) -> list[int]:
    """Apportion clipped weight-proportional quotas, rounding by largest remainder."""
    if quota == len(sizes):
        return [1] * len(sizes)
    if quota == sum(sizes):
        return sizes.copy()

    # Find the scale at which sum(clip(scale * mass, 1, size)) reaches quota.
    # The slope changes only when a cell leaves its floor or reaches capacity.
    breaks = []
    for size, mass in zip(sizes, masses):
        if size > 1:
            breaks.extend(((1.0 / mass, mass), (size / mass, -mass)))
    demand = float(len(sizes))
    previous = slope = 0.0
    for position, slope_change in sorted(breaks):
        at_break = demand + (position - previous) * slope
        if slope > 0 and at_break >= quota - 1e-11:
            scale = previous + (quota - demand) / slope
            break
        previous, demand = position, at_break
        slope += slope_change
    else:
        raise ValueError("Unable to allocate bounded depth quotas")

    ideals = [max(1.0, min(size, round(scale * mass, 11))) for size, mass in zip(sizes, masses)]
    alloc = [math.floor(value) for value in ideals]
    order = sorted(
        (i for i, size in enumerate(sizes) if alloc[i] < size),
        key=lambda i: (-round(ideals[i] - alloc[i], 11), i),
    )
    remainder = quota - sum(alloc)
    if not 0 <= remainder <= len(order):
        raise ValueError("Unable to round bounded depth quotas")
    for i in order[:remainder]:
        alloc[i] += 1
    return alloc


def _sample_month_depth(eligible, cap, salt, d5_cues=None):
    months = defaultdict(list)
    for session in eligible:
        months[(month_bucket_for_session(session),)].append(session)
    months = _pool_small_cells(months, cap)
    month_quotas = _proportional_quotas({month: len(rows) for month, rows in months.items()}, cap)
    cells, quotas = {}, {}
    for month, rows in months.items():
        by_depth = defaultdict(list)
        for session in rows:
            by_depth[depth_bucket_for_session(session)].append(session)
        groups = [((depth,), by_depth[depth], len(by_depth[depth]) * weight)
                  for depth, weight in DEPTH_ALLOCATION_WEIGHTS.items() if by_depth[depth]]
        quota = month_quotas[month]
        while len(groups) > quota:
            # Draw uniformly in the actual merged cell and record its true inclusion probability.
            i = min(range(len(groups) - 1), key=lambda i: len(groups[i][1]) + len(groups[i + 1][1]))
            depths_a, rows_a, mass_a = groups[i]
            depths_b, rows_b, mass_b = groups[i + 1]
            groups[i:i + 2] = [(depths_a + depths_b, rows_a + rows_b, mass_a + mass_b)]
        alloc = _weighted_depth_quotas([len(rows) for _, rows, _ in groups], [mass for _, _, mass in groups], quota)
        for (depths, members, _), q in zip(groups, alloc):
            cells[month + depths] = members
            quotas[month + depths] = q
    return _draw_with_quotas(cells, quotas, identity=_session_id, seed=f"sessions|{salt}", d5_cues=d5_cues)


@dataclass
class SamplingPlan:
    selected_sessions: list[dict]
    session_weights: dict[str, float]
    metadata: dict[str, Any]


def _session_id(s):
    return f"{s.get('client', '')}:{s.get('session_id', '')}"


def plan_semantic_sample(sessions, *, max_sessions=DEFAULT_MAX_SESSIONS, salt="default", force_full=False,
                         d5_cues: set[str] | None = None):
    eligible, excluded = [], Counter()
    for session in sessions:
        ok, why = is_scorable_session(session)
        if ok:
            eligible.append(session)
        else:
            excluded[why] += 1
    total = len(eligible)
    if max_sessions is not None and max_sessions <= 0:
        raise ValueError("max_sessions must be positive; use --full for a census")
    cap = total if force_full or max_sessions is None else min(total, max_sessions)
    gap = compute_snapshot_gap_stats(sessions)
    depths = Counter(depth_bucket_for_session(s) for s in eligible)
    selected, weights, strata = _sample_month_depth(eligible, cap, salt, d5_cues=d5_cues)
    selected.sort(key=lambda s: (str(s.get("started_at") or ""), _session_id(s)))
    return SamplingPlan(selected, weights, {
        "sampling_design_version": SAMPLING_DESIGN_VERSION,
        "policy": "full_scorable" if cap == total else "stratified_sessions",
        "salt": str(salt), "total_input_sessions": len(sessions), "total_scorable_sessions": total,
        "max_sessions": None if force_full else max_sessions, "sampled_sessions": len(selected),
        "selected_sessions": len(selected), "session_weighted": cap < total,
        "sampling_ratio": cap / total if total else 0.0, "weighted": cap < total,
        "excluded_non_scorable_sessions": dict(excluded),
        "full_snapshot_gap_stats": gap, "stratification": ["month", "depth_bucket"],
        "depth_allocation_weights": dict(DEPTH_ALLOCATION_WEIGHTS),
        "population_depth_counts": dict(depths),
        "sampled_depth_counts": dict(Counter(depth_bucket_for_session(s) for s in selected)),
        "sampled_client_counts": dict(Counter(s.get("client", "unknown") for s in selected)),
        "strata": strata,
    })


@dataclass
class EpisodeSamplingPlan:
    selected_ids: set[str]
    episode_weights: dict[str, float]
    metadata: dict[str, Any]


@dataclass
class DecisionSamplingPlan(EpisodeSamplingPlan):
    selected_points: dict[str, set[int]]


def _decision_question_labels(candidates):
    """Put each point in one leaf; reserve distinct representatives where possible."""
    populations = defaultdict(list)
    dimension_counts = Counter()
    for uid, questions in candidates.items():
        for question in questions:
            populations[question].append(uid)
        dimension_counts.update({CHECKS[q]["dimension"] for q in questions})
    natural = {
        uid: min((CHECKS[q]["dimension"] for q in questions), key=lambda dim: (dimension_counts[dim], dim))
        for uid, questions in candidates.items()
    }
    options = {
        question: sorted(uids, key=lambda uid: (natural[uid] != CHECKS[question]["dimension"],
                                               len(candidates[uid]), uid))
        for question, uids in populations.items()
    }
    reserved = {}

    def reserve(question, seen):
        for uid in options[question]:
            if uid in seen:
                continue
            seen.add(uid)
            if uid not in reserved or reserve(reserved[uid], seen):
                reserved[uid] = question
                return True
        return False

    for question in sorted(populations, key=lambda q: (len(populations[q]), q)):
        reserve(question, set())
    return {
        uid: reserved[uid] if uid in reserved else min(
            (q for q in questions if CHECKS[q]["dimension"] == natural[uid]),
            key=lambda q: (len(populations[q]), q),
        )
        for uid, questions in candidates.items()
    }


def _decision_dimension_quotas(sizes, floors, quota):
    """Allocate bounded square-root quotas to keep smaller dimensions represented."""
    if quota == sum(floors.values()):
        return dict(floors)
    if quota == sum(sizes.values()):
        return dict(sizes)
    masses = {dim: math.sqrt(size) for dim, size in sizes.items()}
    breaks = []
    for dim, size in sizes.items():
        if floors[dim] < size:
            mass = masses[dim]
            breaks.extend(((floors[dim] / mass, mass), (size / mass, -mass)))
    # Sweep the intervals of sum(clip(scale * mass, floor, size)).
    total, slope, last = float(sum(floors.values())), 0.0, 0.0
    for point, change in sorted(breaks):
        upcoming = total + slope * (point - last)
        if slope > 0 and upcoming >= quota - 1e-10:
            scale = last + (quota - total) / slope
            break
        total, slope, last = upcoming, slope + change, point
    else:
        raise ArithmeticError("Unable to allocate L3 decision dimension quotas")
    ideals = {dim: round(max(floors[dim], min(size, scale * masses[dim])), 12)
              for dim, size in sizes.items()}
    alloc = {dim: math.floor(ideal) for dim, ideal in ideals.items()}
    order = sorted((dim for dim, n in alloc.items() if n < sizes[dim]),
                   key=lambda dim: (-round(ideals[dim] - alloc[dim], 12), dim))
    for dim in order[:quota - sum(alloc.values())]:
        alloc[dim] += 1
    if sum(alloc.values()) != quota:
        raise ArithmeticError("L3 decision dimension quotas do not sum to the cap")
    return alloc


def _decision_question_quotas(sizes, quota):
    """Equal shares within a dimension, redistributing seats from saturated leaves."""
    keys = sorted(sizes)
    if not keys:
        return {}
    # Use the same bounded allocator as L2, with equal mass for all question
    # types. Sorting gives a deterministic tie break for indivisible seats.
    counts = _weighted_depth_quotas([sizes[k] for k in keys], [1 / len(keys)] * len(keys), quota)
    return dict(zip(keys, counts, strict=True))


def _systematic_indices(population: int, quota: int, offset: int) -> list[int]:
    """Each index occurs in exactly quota of the population possible starts."""
    if not (0 < quota <= population and 0 <= offset < population):
        raise ValueError("Invalid systematic sample bounds")
    # As i and offset vary, the numerators cover range(population * quota)
    # once. Integer division places exactly quota numerators at each index.
    return [(offset + i * population) // quota for i in range(quota)]


def _draw_decision_cells(cells, limits, inventory, salt):
    """Spread decisions over session blocks without changing point-level probabilities."""
    picked, weights, design = [], {}, []
    sessions = {view.target_key for view, _, _ in inventory.values()}
    session_order = {key: _rank(f"block|{salt}", key) for key in sessions}

    def point_order(uid):
        return session_order[inventory[uid][0].target_key], _rank(f"episodes|{salt}", uid), uid

    for key in sorted(cells):
        members = cells[key]
        n, q = len(members), limits[key]
        offset = None
        if q == n:
            chosen = members
        else:
            # The final key component is the question ID or the synthetic pool ID.
            offset = random.Random(f"offset|{salt}|{key[-1]}").randrange(n)
            ordered = sorted(members, key=point_order)
            chosen = [ordered[i] for i in _systematic_indices(n, q, offset)]
        picked.extend(chosen)
        weights.update(dict.fromkeys(chosen, n / q))
        design.append({"cell": list(key), "population": n, "selected": q, "probability": q / n,
                       "offset": offset})
    return picked, weights, design


def plan_decision_sample(pairs, *, max_decisions=DEFAULT_MAX_DECISIONS, salt="default",
                         session_weights=None) -> DecisionSamplingPlan:
    """Sample causal decision points, retaining every candidate at each selected cutoff."""
    if max_decisions is not None and max_decisions <= 0:
        raise ValueError("max_decisions must be positive; use --full for a census")
    inventory, candidates = {}, {}
    for view, record in pairs:
        for ep in record["episodes"]:
            for cutoff, group in group_candidates_by_decision(ep, build_candidate_checks(view, ep)):
                uid = decision_point_id(ep["ep_uid"], cutoff)
                if uid in inventory:
                    raise ValueError("Duplicate decision in sampling population")
                inventory[uid] = (view, ep["ep_uid"], cutoff)
                candidates[uid] = {item["check_id"] for item in group}
    cap = len(inventory) if max_decisions is None else min(max_decisions, len(inventory))
    cells = defaultdict(list)
    for uid, question in sorted(_decision_question_labels(candidates).items()):
        cells[(CHECKS[question]["dimension"], question)].append(uid)
    pooled = cap < len(cells)
    if pooled:
        # A very small explicit cap still needs positive support for every point.
        cells = _pool_small_cells(cells, cap)
        limits = _proportional_quotas({key: len(group) for key, group in cells.items()}, cap)
    else:
        dimensions = defaultdict(dict)
        for key, members in cells.items():
            dimensions[key[0]][key] = len(members)
        quotas = _decision_dimension_quotas({d: sum(groups.values()) for d, groups in dimensions.items()},
                                            {d: len(groups) for d, groups in dimensions.items()}, cap)
        limits = {key: n for dim, groups in dimensions.items()
                  for key, n in _decision_question_quotas(groups, quotas[dim]).items()}
    chosen, conditional, strata = _draw_decision_cells(cells, limits, inventory, salt)

    eligible_dims, selected_dims = Counter(), Counter()
    eligible_questions, selected_questions = Counter(), Counter()
    for questions in candidates.values():
        eligible_dims.update({CHECKS[q]["dimension"] for q in questions})
        eligible_questions.update(questions)
    weights = {}
    points = defaultdict(set)
    for uid in chosen:
        view, ep_uid, cutoff = inventory[uid]
        first_weight = session_weights[view.target_key] if session_weights is not None else 1.0
        weights[uid] = first_weight * conditional[uid]
        points[ep_uid].add(cutoff)
        selected_dims.update({CHECKS[q]["dimension"] for q in candidates[uid]})
        selected_questions.update(candidates[uid])
    return DecisionSamplingPlan(set(weights), weights, {
        "seed": str(salt), "weighted": any(w != 1.0 for w in weights.values()),
        "unit": "decision_point", "limit": max_decisions,
        "policy": "full_eligible_episodes" if cap == len(inventory) else "stratified_episodes",
        "max_episodes": None, "max_decisions": max_decisions, "total_episodes": len(inventory),
        "eligible_episodes": len(inventory), "selected_episodes": len(weights),
        "stratification": ["primary_dimension", "candidate_question_type"],
        "question_allocation": "pooled_proportional" if pooled else "equal_with_capacity",
        "within_cell_sampling": "systematic_session_blocks",
        "dimension_coverage": {d: {"eligible": eligible_dims[d], "selected": selected_dims[d]} for d in DIMENSIONS},
        "question_coverage": {q: {"eligible": eligible_questions[q], "selected": selected_questions[q]} for q in CHECKS},
        "strata": strata,
    }, dict(points))


def _primary_dimensions(inventory, counts):
    """Give overlapping dimensions distinct quota buckets when the population permits."""
    order = sorted(counts, key=lambda d: (counts[d], d not in {"D2", "D5"}, d))
    primary = {uid: next(d for d in order if d in dims) for uid, (_, _, dims) in inventory.items()}
    if len(set(primary.values())) == len(order):
        return primary
    # Find a maximum matching between dimensions and distinct episodes. Only the
    # owners of these few representatives change bucket. They still enter that
    # bucket's normal random draw with the same probability as every peer.
    owners = {}
    choices = {d: sorted((uid for uid, (_, _, dims) in inventory.items() if d in dims),
                         key=lambda uid: (primary[uid] != d, len(inventory[uid][2]), uid))
               for d in order}

    def assign(d, visited):
        for uid in choices[d]:
            if uid in visited:
                continue
            visited.add(uid)
            if uid not in owners or assign(owners[uid], visited):
                owners[uid] = d
                return True
        return False

    for dim in order:
        assign(dim, set())
    primary.update(owners)
    return primary


def plan_episode_sample(pairs, *, max_episodes=DEFAULT_MAX_EPISODES, salt="default",
                        force_full=False, session_weights=None):
    """Freeze the eligible episode population before drawing any L3 verdicts."""
    if max_episodes is not None and max_episodes <= 0:
        raise ValueError("max_episodes must be positive; use --full for a census")
    inventory = {}
    dim_counts, event_counts = Counter(), Counter()
    total_arcs = 0
    for view, record in pairs:
        for ep in record["episodes"]:
            total_arcs += 1
            candidates = build_candidate_checks(view, ep)
            if not candidates:
                continue
            events = {(CHECKS[c["check_id"]]["dimension"], c["event_type"]) for c in candidates}
            dims = {d for d, _ in events}
            uid = ep["ep_uid"]
            if uid in inventory:
                raise ValueError("Duplicate episode identity in sampling population")
            inventory[uid] = (view, events, dims)
            dim_counts.update(dims)
            event_counts.update({e for _, e in events})
    cap = len(inventory) if force_full or max_episodes is None else min(max_episodes, len(inventory))
    cells = defaultdict(lambda: defaultdict(list))
    preferred = {"D2", "D5"}
    primary = _primary_dimensions(inventory, dim_counts)
    for uid, (view, events, _) in inventory.items():
        dim = primary[uid]
        event = min((e for d, e in events if d == dim), key=lambda e: (event_counts[e], e))
        cells[dim][(event, view.client, month_bucket_for_session({"started_at": view.started_at}))].append(uid)
    # Bounded fair quotas by primary dimension. A small bucket is taken in full;
    # D2/D5 receive a second slot each round while all other buckets retain support.
    sizes = {d: sum(map(len, groups.values())) for d, groups in cells.items()}
    if cap < len(cells):
        # A tiny cap cannot guarantee every dimension. Retain as many priority
        # buckets as possible, leaving one draw for every remaining arc together.
        keep = sorted(cells, key=lambda d: (d not in preferred, sizes[d], d))[:cap - 1]
        pooled = {(dim, *cell): ids for dim, groups in cells.items() if dim not in keep
                  for cell, ids in groups.items()}
        cells = {**{d: cells[d] for d in keep}, "mixed": pooled}
        quotas = dict.fromkeys(cells, 1)
    elif cap == len(inventory):
        quotas = sizes.copy()
    else:
        quotas = dict.fromkeys(cells, 0)
        cycle = sorted(cells, key=lambda d: (sizes[d], d)) + sorted(preferred & cells.keys())
        remaining = cap
        while remaining:
            for d in cycle:
                if remaining and quotas[d] < sizes[d]:
                    quotas[d] += 1
                    remaining -= 1
    weights, strata, selected_dims = {}, [], Counter()
    for d, groups in sorted(cells.items()):
        chosen, conditional, design = _draw_cells(groups, quotas[d], identity=str, seed=f"episodes|{salt}")
        for uid in chosen:
            view, _, dims = inventory[uid]
            first_weight = session_weights[view.target_key] if session_weights is not None else 1.0
            weights[uid] = first_weight * conditional[uid]
            selected_dims.update(dims)
        strata.extend(dict(row, primary_dimension=d) for row in design)
    return EpisodeSamplingPlan(set(weights), weights, {
        "seed": str(salt), "weighted": any(w != 1.0 for w in weights.values()),
        "unit": "work_arc", "limit": None if force_full else max_episodes,
        "policy": "full_eligible_episodes" if cap == len(inventory) else "stratified_episodes",
        "max_episodes": None if force_full else max_episodes, "total_episodes": total_arcs,
        "eligible_episodes": len(inventory), "selected_episodes": len(weights),
        "stratification": ["rarest_dimension", "rarest_event", "client", "month"],
        "dimension_coverage": {d: {"eligible": dim_counts[d], "selected": selected_dims[d]} for d in DIMENSIONS},
        "strata": strata,
    })
