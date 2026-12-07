"""Preserve native relationships when an identifier itself embeds a credential."""
import hashlib

from .redaction import redact_data, redact_text


def _identity(raw, counts):
    clean = redact_text(raw, counts)
    if clean == raw:
        return raw
    # This discriminator is private, deterministic and confined to identity fields.
    # Ordinary transcript occurrences receive the standard category placeholder.
    digest = hashlib.sha256(b"ehb-native-identity-v1\0" + raw.encode()).hexdigest()
    return clean + "~ref-" + digest


def _id_field(key):
    return isinstance(key, str) and (key in {"id", "uuid", "client", "session_key"}
                                    or key.endswith(("_id", "_ids", "_uuid", "_uuids")))


def _prepare(value, field, counts):
    if isinstance(value, dict):
        prepared = {}
        for key, item in value.items():
            safe_key = key
            if isinstance(key, str):
                if field == "by_session" and "/" in key:
                    client, sid = key.split("/", 1)
                    safe_key = _identity(client, counts) + "/" + _identity(sid, counts)
                elif field in {"owners", "alternate_views", "usage_by_message", "usage_by_response",
                               "by_client"} or (field or "").endswith("_by_client"):
                    safe_key = _identity(key, counts)
            if key in {"arguments", "result", "answer_parts", "headers", "cookies"}:
                # Arbitrary external tool/client data does not declare native owners.
                prepared[safe_key] = item
            else:
                prepared[safe_key] = _prepare(item, key if isinstance(key, str) else None, counts)
        return prepared
    if isinstance(value, (list, tuple)):
        items = [_prepare(item, field, counts) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, str) and _id_field(field) and field.casefold() not in {"aws_access_key_id", "access_key_id"}:
        return _identity(value, counts)
    return value


def redact_record(value, counts=None):
    """Redact a canonical L1 record or native telemetry while preserving its join keys."""
    return redact_data(_prepare(value, None, counts), counts)
