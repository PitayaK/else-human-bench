"""Stable online material IDs from native, structured Google Workspace connector calls."""
import json
import re

ID = re.compile(r"[A-Za-z0-9_-]+\Z")
URL_PATH = {"document": "document", "spreadsheet": "spreadsheets", "presentation": "presentation"}
READ_ACTIONS = {
    "get_document": "document", "get_document_text": "document", "get_document_tables": "document",
    "get_presentation": "presentation", "get_presentation_text": "presentation",
    "get_presentation_outline": "presentation", "get_presentation_tables": "presentation",
    "get_spreadsheet_cells": "spreadsheet", "get_spreadsheet_range": "spreadsheet",
    "get_spreadsheet_metadata": "spreadsheet", "search_spreadsheet_rows": "spreadsheet",
}
WRITE_ACTIONS = {f"batch_update_{kind}": kind for kind in URL_PATH}
PREFIXES = ("mcp__codex_apps__google_drive_", "mcp__google_drive__", "google_drive.")


def _mapping(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _id(args, kind, prefix=""):
    raw = args.get(prefix + kind + "_id")
    if isinstance(raw, str) and ID.fullmatch(raw):
        return raw
    url = args.get(prefix + kind + "_url")
    if isinstance(url, str):
        matched = re.fullmatch(r"https://docs\.google\.com/" + URL_PATH[kind] +
                               r"/d/([A-Za-z0-9_-]+)(?:[/?#].*)?", url)
        if matched:
            return matched[1]
    return None


def attach_material_objects(step):
    """Decode targets in place after parsing. The tool outcome is checked separately."""
    name = step.get("tool_name") or ""
    operation = next((name[len(prefix):] for prefix in PREFIXES if name.startswith(prefix)), None)
    if operation not in READ_ACTIONS and operation not in WRITE_ACTIONS and operation != "create_presentation_from_template":
        return
    args = _mapping(step.get("arguments"))
    records = list(step.get("material_objects", []))

    def add(kind, identifier, action, **extra):
        if not identifier:
            return
        item = {"scope": "google_drive", "id": identifier, "kind": kind, "action": action, **extra}
        if item not in records:
            records.append(item)

    if operation in READ_ACTIONS:
        kind = READ_ACTIONS[operation]
        add(kind, _id(args, kind), "read")
    elif operation in WRITE_ACTIONS:
        requests = args.get("requests")
        if isinstance(requests, str):
            try:
                requests = json.loads(requests)
            except ValueError:
                return
        if not isinstance(requests, list) or not requests:
            return
        kind = WRITE_ACTIONS[operation]
        add(kind, _id(args, kind), "write")
    else:
        add("presentation", _id(args, "presentation", "template_"), "read", asset_kind="template")
        result = _mapping(step.get("result"))
        result = _mapping(result.get("structuredContent")) or result
        created = result.get("presentationId") or result.get("presentation_id")
        if isinstance(created, str) and ID.fullmatch(created):
            add("presentation", created, "write")
    if records:
        step["material_objects"] = records
