"""Preserve native counts and price only usage linked to the model that generated it."""
from collections import Counter, defaultdict

from .facts import TOKEN_FIELDS, ratio
from .model_prices import PriceCatalog, Subtotal, components

COVERAGE_FIELDS = (
    "sessions_total", "sessions_with_observed_usage", "sessions_with_usage_on_every_turn",
    "sessions_with_partial_turn_usage", "sessions_with_session_only_usage",
    "sessions_without_observed_usage", "observed_turns", "total_turns",
)


UNPRICED_REASON_LABELS = {
    "missing_model_attribution": "有用量，但无法确定对应模型",
    "model_not_in_catalog": "日志中的模型名或别名无法匹配价表",
    "missing_unit_price": "对应的用量类别缺少公开单价",
    "tier_not_determined": "无法确定适用的价格档位",
    "cache_write_ttl_unknown": "缓存写入时长未知，各档价格不同",
    "missing_usage_split": "只记录了总量，缺少用量分项",
    "inconsistent_usage_split": "分项与原生总量不符",
    "separate_reasoning_price": "推理输出单独计价，缺少可分配的数量",
    "pricing_time_unknown": "缺少请求时间或可靠的起止范围",
    "historical_price_not_covered": "使用时段缺少可核实的历史费率",
    "historical_price_ambiguous": "可能的请求时段跨越不同费率",
    "model_alias_not_valid_for_usage_time": "无法在使用时段确认模型别名对应的原厂型号",
}


def observed(record):
    return bool(record) and record.get("is_observed") is not False and record.get("total_tokens") is not None


class TokenSum:
    def __init__(self):
        self.exact = dict.fromkeys(TOKEN_FIELDS, 0)
        self.unsplit = 0
        self.total = 0
        self.observed = 0
        self.aggregate_only = 0
        self.missing = 0

    def add(self, record):
        if not observed(record):
            self.missing += 1
            return
        total = int(record["total_tokens"])
        self.observed += 1
        self.total += total
        if record.get("is_exact_split") and all(record.get(k) is not None for k in TOKEN_FIELDS):
            for key in TOKEN_FIELDS:
                self.exact[key] += int(record[key])
        else:
            self.unsplit += total
            self.aggregate_only += 1

    def render(self):
        exact_total = sum(self.exact.values())
        exact_known = self.observed > self.aggregate_only
        return {
            "total_tokens": self.total if self.observed else None,
            "exact_split_tokens": self.exact if exact_known else None,
            "exact_split_shares": {k: ratio(v, exact_total) for k, v in self.exact.items()} if exact_known else None,
            "exact_split_share_denominator_tokens": exact_total,
            "aggregate_only_tokens": self.unsplit,
            "aggregate_only_usage_records": self.aggregate_only,
            "observed_usage_records": self.observed,
            "unobserved_usage_records": self.missing,
            "is_estimated": self.aggregate_only > 0,
        }


def tokens(sessions, pricing=None):
    catalog = PriceCatalog(pricing)
    clients = defaultdict(TokenSum)
    all_usage = TokenSum()
    coverage = defaultdict(Counter)
    accounts = defaultdict(Subtotal)
    recorded_names = defaultdict(set)
    for session in sessions:
        client = session["client"]
        client_sum = clients[client]
        turns = session["turns"]
        observed_turns = sum(observed(t.get("usage")) for t in turns)
        if observed(session.get("usage")):
            records = [(session["usage"], session.get("usage_events"), None)]
        else:
            records = [(t.get("usage"), t.get("usage_events"), t.get("submitted_at") or t.get("timestamp"))
                       for t in turns]
            if session.get("unallocated_usage"):
                records.append((session["unallocated_usage"], session.get("unallocated_usage_events"), None))
        before = client_sum.observed
        for record, events, turn_start in records:
            client_sum.add(record)
            all_usage.add(record)
            if not observed(record):
                continue
            for event in components(record, events):
                name = event.get("model_name")
                if (catalog.historical and turn_start and event.get("is_single_request")
                        and not event.get("request_timestamp") and not event.get("request_not_before")):
                    event = dict(event, request_not_before=turn_start)
                resolved, quote, unavailable = catalog.quote(name, event, client)
                model_key = (resolved, None if resolved else name)
                account = accounts[client, model_key]
                if name:
                    recorded_names[model_key].add(name)
                account.measure(event, quote, unavailable)
        c = coverage[client]
        c["sessions_total"] += 1
        c["total_turns"] += len(turns)
        c["observed_turns"] += observed_turns
        if client_sum.observed == before:
            c["sessions_without_observed_usage"] += 1
        else:
            c["sessions_with_observed_usage"] += 1
            if not observed_turns:
                c["sessions_with_session_only_usage"] += 1
            elif observed_turns == len(turns):
                c["sessions_with_usage_on_every_turn"] += 1
            else:
                c["sessions_with_partial_turn_usage"] += 1

    model_totals = defaultdict(Subtotal)
    model_clients = defaultdict(dict)
    client_prices = defaultdict(Subtotal)
    grand = Subtotal()
    for (client, key), subtotal in accounts.items():
        client_prices[client].merge(subtotal)
        model_totals[key].merge(subtotal)
        detail = subtotal.render()
        model_clients[key][client] = {
            "native_tokens": detail["priced_tokens"] + detail["unpriced_tokens"],
            "priced_tokens": detail["priced_tokens"], "unpriced_tokens": detail["unpriced_tokens"],
            "priced_subtotal_usd": detail["priced_subtotal_usd"],
        }
        grand.merge(subtotal)

    by_model = []
    for key, subtotal in model_totals.items():
        model_id, unlisted_name = key
        detail = subtotal.render(detailed=True)
        by_model.append({
            "model_id": model_id, "logged_names": sorted(recorded_names[key]),
            "label": model_id or unlisted_name or "未能归属到具体模型",
            "native_tokens": detail["priced_tokens"] + detail["unpriced_tokens"],
            "by_client": model_clients[key], **detail,
        })
    by_model.sort(key=lambda row: (-(row["priced_tokens"] + row["unpriced_tokens"]), row["label"]))
    by_client = {}
    for client, subtotal in sorted(clients.items()):
        c = coverage[client]
        by_client[client] = {**subtotal.render(), **client_prices[client].render(), "sessions": c["sessions_total"],
                             **{k: c[k] for k in COVERAGE_FIELDS}}
    return {
        "by_client": by_client, "by_model": by_model,
        "total": {**all_usage.render(), **grand.render()},
        "coverage": {k: sum(c[k] for c in coverage.values()) for k in COVERAGE_FIELDS},
        "pricing_catalog": catalog.metadata,
        "coverage_note": ("按调用时的原厂标准在线美元费率对原生 token 估值；有效期、价格类别、"
                          "计费档位或模型缺少证据时，对应 token 单列为未定价。"
                          if catalog.historical else "所有计数沿用客户端原生 token。每次调用按可辨认的模型、用量类别和快照单价估价。"
                          "缺少模型、可适用的单价或用量拆分时，对应 token 进入未定价项。未观测用量的会话单列。"),
    }
