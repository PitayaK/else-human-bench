"""Native execution identifiers shared by cleaning and run-level measurement."""


def identifier(value):
    if isinstance(value, (str, int)) and not isinstance(value, bool) and str(value):
        return str(value)
    return None


def run_boundary(record):
    if record.get("run_boundary_conflict"):
        return None, True
    native = identifier(record.get("native_turn_id"))
    declared = record.get("run_boundary")
    if isinstance(declared, dict) and declared.get("basis"):
        key = identifier(declared.get("id"))
        if native is not None and key is not None and native != key:
            return None, True
        return native or key, False
    return native, False


def merge_run_boundary(original, other):
    """Preserve any verifiable edge from two matched observations; expose contradictions."""
    key, conflicting = run_boundary(original)
    alternate, other_conflict = run_boundary(other)
    scopes = {r.get("native_run_source_session_id") for r in (original, other)
              if r.get("native_run_source_session_id")}
    if conflicting or other_conflict or len(scopes) > 1 or (key and alternate and key != alternate):
        original["run_boundary_conflict"] = True
        return False
    if alternate is not None:
        for name in ("native_turn_id", "run_boundary", "native_run_source_session_id"):
            if original.get(name) is None and other.get(name) is not None:
                original[name] = other[name]
    return True
