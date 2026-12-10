"""Two-stage stratified sampling of readable sessions and eligible work episodes."""
from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .context_builder import _is_metadata_only_turn
from .candidates import build_candidate_checks
from .schemas import CHECKS, DIMENSIONS

SAMPLING_DESIGN_VERSION = 2
DEFAULT_MAX_SESSIONS = 100
DEFAULT_MAX_EPISODES: int | None = None
SHALLOW_FLOOD_RATIO = 0.65
MIN_DEEP_QUOTA = 40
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
    has_readable = any(not _is_metadata_only_turn(t) for t in turns)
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
            if _is_metadata_only_turn(t):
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


def _draw_cells(cells, quota, *, identity, seed):
    """Every sampled cell has a positive quota. Pool small cells if the cap requires it."""
    if not cells:
        return [], {}, []
    if quota <= 0:
        raise ValueError("Sampling quota must be positive")
    if len(cells) > quota:
        # Preserve large cells. Combine adjacent small cells in event/client/month
        # order up to roughly one draw's population, instead of putting every
        # unrepresented stratum into a single, arbitrarily under-sampled tail.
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
        cells = combined

    sizes = {k: len(v) for k, v in cells.items()}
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
    picked, weights, design = [], {}, []
    for key in sorted(cells):
        n, q = sizes[key], alloc[key]
        chosen = sorted(cells[key], key=lambda x: (_rank(seed, identity(x)), identity(x)))[:q]
        picked.extend(chosen)
        weights.update({identity(x): n / q for x in chosen})
        design.append({"cell": list(key), "population": n, "selected": q, "probability": q / n})
    return picked, weights, design


@dataclass
class SamplingPlan:
    selected_sessions: list[dict]
    session_weights: dict[str, float]
    metadata: dict[str, Any]


def _session_id(s):
    return f"{s.get('client', '')}:{s.get('session_id', '')}"


def plan_semantic_sample(sessions, *, max_sessions=DEFAULT_MAX_SESSIONS, salt="default", force_full=False):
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
    deep_n = depths["7-20"] + depths["21+"]
    floor = min(MIN_DEEP_QUOTA, deep_n, cap // 3)
    protect = bool(total and depths["1-2"] / total > SHALLOW_FLOOD_RATIO
                   and deep_n >= 10 and cap * deep_n / total < floor)
    cells = defaultdict(lambda: defaultdict(list))
    for s in eligible:
        depth = depth_bucket_for_session(s)
        block = "deep" if protect and depth in ("7-20", "21+") else "other"
        cells[block][(month_bucket_for_session(s), depth)].append(s)
    selected, weights, strata = [], {}, []
    for block, groups in sorted(cells.items()):
        quota = (floor if block == "deep" else cap - floor) if protect else cap
        items, w, design = _draw_cells(groups, quota, identity=_session_id, seed=f"sessions|{salt}")
        selected.extend(items)
        weights.update(w)
        strata.extend(dict(row, block=block) for row in design)
    selected.sort(key=lambda s: (str(s.get("started_at") or ""), _session_id(s)))
    return SamplingPlan(selected, weights, {
        "sampling_design_version": SAMPLING_DESIGN_VERSION,
        "policy": "full_scorable" if cap == total else "stratified_sessions",
        "salt": str(salt), "total_input_sessions": len(sessions), "total_scorable_sessions": total,
        "max_sessions": None if force_full else max_sessions, "sampled_sessions": len(selected),
        "selected_sessions": len(selected), "session_weighted": cap < total,
        "sampling_ratio": cap / total if total else 0.0, "weighted": cap < total,
        "water_flooding_protection_applied": protect, "excluded_non_scorable_sessions": dict(excluded),
        "full_snapshot_gap_stats": gap, "stratification": ["month", "depth_bucket"],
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
        "policy": "full_eligible_episodes" if cap == len(inventory) else "stratified_episodes",
        "max_episodes": None if force_full else max_episodes, "total_episodes": total_arcs,
        "eligible_episodes": len(inventory), "selected_episodes": len(weights),
        "stratification": ["rarest_dimension", "rarest_event", "client", "month"],
        "dimension_coverage": {d: {"eligible": dim_counts[d], "selected": selected_dims[d]} for d in DIMENSIONS},
        "strata": strata,
    })
