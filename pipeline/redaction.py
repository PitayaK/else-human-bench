"""Deterministic, local credential masking for persisted JSON and outbound text.

All returned counts are occurrence counts keyed by a fixed category vocabulary.
No matched value, substring, digest, or reversible mapping is retained in an audit.
"""
from __future__ import annotations

import re
from collections import Counter

REDACTION_VERSION = "credential-rules-v1"

# Bare tokens need a recognisable provider prefix. Arbitrary passwords, base64 and
# hex strings are considered only when the surrounding syntax identifies a secret.
_PROVIDERS = {
    "anthropic_key": r"sk-ant-[A-Za-z0-9_-]{16,}",
    "openrouter_key": r"sk-or-(?:v1-)?[A-Za-z0-9_-]{20,}",
    "openai_key": r"sk-(?:(?:proj|svcacct|admin)-)?[A-Za-z0-9_-]{20,}",
    "google_key": r"AIza[A-Za-z0-9_-]{35}",
    "vercel_token": r"vcp_[A-Za-z0-9_-]{16,}",
    "github_token": r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})",
    "gitlab_token": r"glpat-[A-Za-z0-9_-]{16,}",
    "aws_access_key_id": r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "stripe_key": r"(?:(?:sk_live|rk_live|whsec)_[A-Za-z0-9]{16,})",
    "slack_token": r"(?:(?:xoxe\.)?xox[baprscd]-[A-Za-z0-9_%+=/-]{12,}|xapp-[A-Za-z0-9-]{18,})",
    "huggingface_token": r"hf_[A-Za-z0-9]{20,}",
    "notion_token": r"(?:ntn_|secret_)[A-Za-z0-9]{32,}",
    "supabase_token": r"(?:sbp_[A-Fa-f0-9]{40}|sb_secret_[A-Za-z0-9_-]{16,})",
    "npm_token": r"npm_[A-Za-z0-9]{20,}",
    "pypi_token": r"pypi-[A-Za-z0-9_-]{24,}",
    "telegram_bot_token": r"[0-9]{6,12}:[A-Za-z0-9_-]{30,}",
    "linear_key": r"lin_(?:api|oauth)_[A-Za-z0-9]{20,}",
    "groq_key": r"gsk_[A-Za-z0-9]{20,}",
    "jwt": r"eyJ[A-Za-z0-9_-]{3,}\.[A-Za-z0-9_-]{3,}\.[A-Za-z0-9_-]{4,}",
}
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9_])(?:"
    + "|".join(f"(?P<{key}>{pattern})" for key, pattern in _PROVIDERS.items())
    + r")(?![A-Za-z0-9_-])"
)
# A gateway may embed the Telegram token directly after the literal /bot.
_TELEGRAM_URL = re.compile(r"(https://api\.telegram\.org/bot)([0-9]{6,12}:[A-Za-z0-9_-]{30,})(?=[/?#\s]|$)", re.I)
_PEM_EDGE = re.compile(r"-----(BEGIN|END) ((?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?)-----")
_PEM_BODY_LINE = re.compile(r"(?:\r?\n|\\r\\n|\\n)[ \t]*[A-Za-z0-9+/]{16,}={0,2}(?=[\s\\\"\x27]|$)")
_DB_PASSWORD = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb|rediss?|amqps?|https?)"
    r"(?:\+[a-z0-9_-]+)?://[^/\s:@?#\"'<>]*:(?P<value>[^\s/?#\"'<>]+)@",
    re.I,
)
_NAME = (r"(?:[a-z0-9]+[_-])*(?:api[_-]?key|token|secret(?:[_-]?(?:access[_-]?)?key)?|"
         r"password|passwd|passphrase|private[_-]?key)|"
         r"accessToken|refreshToken|sessionToken|authToken|clientSecret|secretAccessKey|"
         r"authorization|proxy-authorization|x-api-key|cookie|set-cookie")
_TOKEN_METADATA = {
    "max_token", "min_token", "total_token", "input_token", "output_token", "cached_token",
    "cache_read_token", "cache_write_token", "cost_per_token", "price_per_token",
    "bos_token", "eos_token", "pad_token", "unk_token", "mask_token", "sep_token", "cls_token",
}
_NAME_RE = re.compile(r"^(?:" + _NAME + r")$", re.I | re.ASCII)
# Preserve the spelling and exact delimiters of quoted JSON, shell flags, and
# HTTP headers. A quoted flag/comma also covers serialized argv pairs.
_FIELD = re.compile(
    r"(?<![A-Za-z0-9_-])(?P<flag>--)?(?P<name>" + _NAME + r")"
    r"(?![A-Za-z0-9_-])(?P<keyquote>\\*[\"'\x60])?"
    r"(?:(?P<sep>[ \t]*[:=][ \t\r\n]*)|(?P<comma>[ \t]*,[ \t]*)|(?P<space>[ \t]+))",
    re.I | re.ASCII,
)
_SCHEME = re.compile(r"(Bearer|Basic)[ \t]+", re.I)
_COOKIE_PAIR = re.compile(r"(?P<name>[!#$%&'*+\-.^_\x60|~A-Za-z0-9]+)[ \t]*=[ \t]*")
_COOKIE_NAME = re.compile(
    r"^(?:__secure-|__host-)?(?:sid|connect\.sid|session(?:[_-]?(?:id|key|token))?|"
    r"(?:[a-z0-9._-]+[._-])session(?:[._-]?(?:id|key|token))?|"
    r"jsessionid|phpsessid|asp\.net_sessionid|auth(?:entication)?|token(?:_v2)?|_session|(?:auth|session)_cookie|"
    r"(?:auth|access|refresh|id|csrf|xsrf)[._-]?token|jwt|cf_authorization|"
    r"sb-[a-z0-9]{5,40}-auth-token|_oauth2_proxy|awselbauthsessioncookie(?:-[0-9]+)?)(?:\.[0-9]+)?$", re.I,
)
_MARKER = re.compile(r"\[REDACTED:[a-z_]+\]")
_TEMPLATE_VALUE = re.compile(r"\$\{[A-Za-z_]\w*\}|\{\{[^{}\r\n]*\}\}")
_BRACE_REFERENCE = re.compile(r"^(?:\$\{[^}]*\}|\$[A-Za-z_]\w*|%[A-Za-z_]\w*%|"
                              r"\{\{.*?\}\}|<[^<>]*>|\[[A-Z_ ]+\])$")
_PLACEHOLDER = re.compile(r"^(?:x+|\*+|\.{2,}|…+|true|false|null|none|undefined|"
                          r"placeholder|redacted|masked|changeme|replace[_-]?me|"
                          r"(?:your|insert|replace|example|sample|dummy)[-_ ]"
                          r"(?:(?:own|api|access|secret|private)[-_ ])*(?:key|token|password|secret)"
                          r"(?:[-_ ]here)?)$", re.I)
_REFERENCE = re.compile(r"^(?:(?:process\.env|os\.environ|config|settings|args|kwargs|self|env)[.\[]|"
                        r"(?:getenv|os\.getenv|str|SecretStr)\()")
_BARE_END = re.compile(r"""[\s"'&;,#)\]}<>\x60\\|]""")
_SHELL_BARE = re.compile(r"""(?:\\[^\r\n]|[^\s"';&|<>()\x60\\])+""")
_NEXT_PROPERTY = re.compile(r"\s*:")
_QUOTE = re.compile(r"""\\*["'\x60]""")
_TYPE = r"(?:str|bytes|string|String|SecretStr|int|bool|Optional\[(?:str|bytes|SecretStr)\])"
_ANNOTATED_ASSIGNMENT = re.compile(_TYPE + r"(?:\s*\|\s*None)?[ \t]*=[ \t]*")
_CODE_SYMBOL = re.compile(r"(?:[A-Za-z_]\w*\.[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|"
                          r"(?:existing|current|provided|supplied|my)(?:Token|Key|Password|Secret))$")
_COOKIE_SEP = re.compile(r"[ \t]*;[ \t]*")
_FLAT_OBJECT = re.compile(r"\{[^{}]*\}")
_NAMED_FIELD = re.compile(r"""(?P<q>\\*["'])(?P<key>name|value)(?P=q)[ \t\r\n]*:[ \t\r\n]*""")
_COOKIE_END = re.compile(r"""[\s;"'\\]""")


def _marker(kind: str, counts) -> str:
    if counts is not None:
        counts[kind] += 1
    return f"[REDACTED:{kind}]"


def _literal(value: str, *, expression=False) -> bool:
    if not value or _MARKER.fullmatch(value) or _PLACEHOLDER.fullmatch(value) or _BRACE_REFERENCE.fullmatch(value):
        return False
    if expression and (value.startswith(("$(", "${", "{{")) or re.match(r"^\$[A-Za-z_]\w*/", value)):
        return False
    if expression:
        if _REFERENCE.match(value) or _CODE_SYMBOL.fullmatch(value) or re.fullmatch(_TYPE, value):
            return False
        if value.startswith(("~/", "./", "../", "/tmp/", "/home/", "/Users/", "/private/")):
            return False
        if value.isidentifier() and (value.lower() in {"key", "token", "secret", "password", "api_key", "api_token"}
                                     or (_NAME_RE.fullmatch(value) and "_" in value)):
            return False
    return True


def _kind(name: str) -> str | None:
    if not _NAME_RE.fullmatch(name):
        return None
    norm = name.lower().replace("-", "_")
    if norm in _TOKEN_METADATA:
        return None
    if norm in ("authorization", "proxy_authorization"):
        return "auth"
    if norm in ("cookie", "set_cookie"):
        return "cookies"
    if norm == "aws_secret_access_key" or name == "SecretAccessKey":
        return "aws_secret_key"
    return "secret"


def _typed_value(value, kind, counts, *, expression=False):
    if not _literal(value, expression=expression):
        return value
    if kind == "secret":
        prefix = _TOKEN.fullmatch(value)
        if prefix:
            kind = prefix.lastgroup
    return _marker(kind, counts)


def _mask_pem(text, counts):
    # Match complete blocks linearly. For a clipped block, remove only actual
    # base64 body lines following the header, leaving subsequent prose intact.
    begin = None
    spans = []
    def add_partial(header):
        end = header.end()
        while (line := _PEM_BODY_LINE.match(text, end)) is not None:
            end = line.end()
        if end != header.end():
            spans.append((header.start(), end))

    for edge in _PEM_EDGE.finditer(text):
        if edge[1] == "BEGIN":
            if begin is not None:
                add_partial(begin)
            begin = edge
        elif begin is not None and edge[2] == begin[2]:
            spans.append((begin.start(), edge.end()))
            begin = None
    if begin is not None:
        add_partial(begin)
    if not spans:
        return text
    cursor = 0
    pieces = []
    for start, end in spans:
        pieces.extend((text[cursor:start], _marker("private_key", counts)))
        cursor = end
    return "".join(pieces) + text[cursor:]


def _value_span(text, start, *, shell=False):
    """Return the value span and end of its delimiter, keeping all quoting intact."""
    marker = _MARKER.match(text, start) or _TEMPLATE_VALUE.match(text, start)
    if marker:
        return start, marker.end(), marker.end()
    quote = _QUOTE.match(text, start)
    if quote:
        delim = quote[0]
        pos = quote.end()
        begin = pos
        while True:
            end = text.find(delim, pos)
            if end < 0:
                # Source can be a clipped log or a shell snippet.
                newline = text.find("\n", begin)
                end = len(text) if newline < 0 else newline
                return begin, end, end
            if len(delim) > 1 or (end == begin or text[end-1] != "\\"):
                return begin, end, end + len(delim)
            # A quote preceded by an even number of backslashes closes JSON strings.
            i = end - 1
            while i >= begin and text[i] == "\\":
                i -= 1
            if (end - i - 1) % 2 == 0:
                return begin, end, end + 1
            pos = end + 1
    if shell:
        word = _SHELL_BARE.match(text, start)
        end = word.end() if word else start
        return start, end, end
    boundary = _BARE_END.search(text, start)
    end = boundary.start() if boundary else len(text)
    return start, end, end


def _cookie_edits(text, pos, counts):
    # Walk only consecutive cookie name/value pairs. A later CLI option or
    # header on the same line is handled normally by the outer field scanner.
    while (pair := _COOKIE_PAIR.match(text, pos)) is not None:
        pos = pair.end()
        if _QUOTE.match(text, pos) or _MARKER.match(text, pos):
            begin, end, tail = _value_span(text, pos)
        else:
            boundary = _COOKIE_END.search(text, pos)
            begin = pos
            end = tail = boundary.start() if boundary else len(text)
        if _COOKIE_NAME.fullmatch(pair["name"]):
            value = text[begin:end]
            masked = _typed_value(value, "cookie", counts)
            if masked != value:
                yield begin, end, masked
        sep = _COOKIE_SEP.match(text, tail)
        if not sep:
            break
        pos = sep.end()


def _mask_cookie(value, counts):
    parts = []
    cursor = 0
    for begin, end, masked in _cookie_edits(value, 0, counts):
        parts.extend((value[cursor:begin], masked))
        cursor = end
    return "".join(parts) + value[cursor:] if parts else value


def _auth_value(value, counts):
    scheme = _SCHEME.match(value)
    if not scheme:
        return _typed_value(value, "secret", counts)
    begin, end, _ = _value_span(value, scheme.end())
    return value[:begin] + _typed_value(value[begin:end], scheme[1].lower()+"_token", counts) + value[end:]


def _array_edits(text, start, name, counts):
    """Inspect literal strings in a serialized repeated HTTP header or secret field."""
    pos = start + 1
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if not _QUOTE.match(text, pos):
            break
        left, right, pos = _value_span(text, pos)
        original = text[left:right]
        masked = _keyed(original, name, counts)
        if masked != original:
            yield left, right, masked
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != ",":
            break
        pos += 1


def _mask_fields(text, counts):
    parts = []
    cursor = 0
    for field in _FIELD.finditer(text):
        if field.start() < cursor:
            continue
        flag = field["flag"]
        if field["space"] and not flag:
            continue
        if field["comma"]:
            if not field["keyquote"]:
                continue
            opening = field.start() - len(field["keyquote"])
            # A JSON header pair starts at '['. A string value naming a header
            # (as in a HAR object) is not itself a header/assignment.
            if not flag:
                before = opening - 1
                while before >= 0 and text[before].isspace():
                    before -= 1
                if field["name"].lower() not in {"authorization", "cookie", "x-api-key"} or before < 0 or text[before] != "[":
                    continue
        kind = _kind(field["name"])
        if kind is None:
            continue
        start = field.end()
        if field["comma"] and _QUOTE.match(text, start):
            _, _, after_value = _value_span(text, start)
            if _NEXT_PROPERTY.match(text, after_value):
                continue  # Next JSON object property, not a value following a CLI option.
        if start >= len(text):
            continue
        if text[start] == "{" or (text[start] == "[" and not _MARKER.match(text, start)):
            if text[start] == "[" and field["keyquote"] and field["sep"]:
                for begin, end, masked in _array_edits(text, start, field["name"], counts):
                    parts.extend((text[cursor:begin], masked))
                    cursor = end
            continue
        if kind == "cookies":
            quote = _QUOTE.match(text, start)
            for begin, end, masked in _cookie_edits(text, quote.end() if quote else start, counts):
                parts.extend((text[cursor:begin], masked))
                cursor = end
            continue
        elif kind == "auth":
            quote = _QUOTE.match(text, start)
            scheme = _SCHEME.match(text, quote.end() if quote else start)
            if scheme:
                begin, end, _ = _value_span(text, scheme.end())
                masked = _typed_value(text[begin:end], scheme[1].lower() + "_token", counts)
            else:
                begin, end, _ = _value_span(text, start)
                masked = _typed_value(text[begin:end], "secret", counts, expression=not quote)
        else:
            if field["sep"] and field["sep"].strip() == ":":
                annotation = _ANNOTATED_ASSIGNMENT.match(text, start)
                if annotation:
                    start = annotation.end()
            query_value = field.start() > 0 and text[field.start()-1] in "?&"
            shell_value = not query_value and (flag or (field["sep"] and field["sep"].strip() == "=" and not field["keyquote"]))
            begin, end, delim_end = _value_span(text, start, shell=shell_value)
            raw = text[begin:end]
            if flag and not field["sep"] and begin == start and raw.startswith("--"):
                continue
            # A name followed by '(' or '[' is a variable expression or function call.
            if not _QUOTE.match(text, start) and (
                raw.endswith(("(", "[")) or
                re.match(r"^[A-Za-z_][\w.]*[([]", raw) or
                (delim_end < len(text) and text[delim_end:delim_end+1] == "(")
            ):
                continue
            masked = _typed_value(raw, kind, counts, expression=not flag and not query_value and begin == start)
            if (masked != raw and field["keyquote"] and field["sep"] and field["sep"].strip() == ":"
                    and start == begin and re.fullmatch(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", raw)):
                masked = field["keyquote"] + masked + field["keyquote"]
        if masked != text[begin:end]:
            parts.extend((text[cursor:begin], masked))
            cursor = end
    return "".join(parts) + text[cursor:] if parts else text


def _mask_named_values(text, counts):
    """Mask serialized HAR/header records in free text, preserving their exact spelling/format."""
    def object_fields(match):
        record = match[0]
        name = value = None
        pos = 0
        for field in _NAMED_FIELD.finditer(record):
            if field.start() < pos or not _QUOTE.match(record, field.end()):
                continue
            left, right, pos = _value_span(record, field.end())
            if field["key"] == "name":
                name = record[left:right]
            else:
                value = left, right
        name = name.removeprefix("--") if name else None
        if not name or value is None or not _kind(name):
            return record
        left, right = value
        return record[:left] + _keyed(record[left:right], name, counts) + record[right:]
    return _FLAT_OBJECT.sub(object_fields, text)


def redact_text(text: str, counts: Counter | None = None) -> str:
    """Replace only recognised credential values and optionally count each replacement."""
    if "-----BEGIN " in text:
        text = _mask_pem(text, counts)
    if "://" in text:
        def db(match):
            masked = _typed_value(match["value"], "url_password", counts)
            return match[0][:match.start("value")-match.start()] + masked + "@"
        text = _DB_PASSWORD.sub(db, text)
        if "api.telegram.org/bot" in text:
            text = _TELEGRAM_URL.sub(lambda m: m[1]+_marker("telegram_bot_token", counts), text)
    if "name" in text and "value" in text and "{" in text:
        text = _mask_named_values(text, counts)
    if any(c in text for c in ("=", ":", "--", ",")):
        text = _mask_fields(text, counts)
    return _TOKEN.sub(lambda m: _marker(m.lastgroup, counts), text)


def _keyed(value: str, key: str, counts, *, cookie_fields=False):
    kind = _kind(key)
    if kind == "auth":
        return redact_text(_auth_value(value, counts), counts)
    if kind == "cookies" or key.casefold() == "cookies":
        return redact_text(_mask_cookie(value, counts), counts)
    if cookie_fields and _COOKIE_NAME.fullmatch(key):
        return _typed_value(value, "cookie", counts)
    if kind:
        if "-----BEGIN " in value:
            return redact_text(value, counts)
        return redact_text(_typed_value(value, kind, counts), counts)
    return redact_text(value, counts)


def redact_data(value, counts: Counter | None = None):
    """Return sanitized JSON values, including keys and credential-aware header/argv structures."""
    return _walk(value, counts)


def _walk(value, counts, *, field=None, cookie_fields=False):
    if isinstance(value, str):
        return _keyed(value, field, counts, cookie_fields=cookie_fields) if field else redact_text(value, counts)
    if type(value) in (int, float) and field and _kind(field) in ("secret", "aws_secret_key"):
        return _marker(_kind(field), counts)
    if isinstance(value, dict):
        name = value.get("name")
        result = {}
        # Reserve unaffected keys. A collision must not silently overwrite a receipt or message.
        for key, item in value.items():
            safe_key = redact_text(key, counts) if isinstance(key, str) else key
            if safe_key in result or (key != safe_key and safe_key in value):
                stem = safe_key
                n = 2
                while safe_key in result or safe_key in value:
                    safe_key = f"{stem}#{n}"
                    n += 1
            label = key if isinstance(key, str) else None
            if key == "value":
                if isinstance(name, str):
                    label = name.removeprefix("--")
                elif field and _kind(field):
                    label = field
            result[safe_key] = _walk(item, counts, field=label,
                                     cookie_fields=field in ("cookie", "cookies", "set-cookie") or cookie_fields)
        return result
    if isinstance(value, (list, tuple)):
        items = []
        for i, item in enumerate(value):
            label = field
            if i and isinstance(value[i-1], str):
                prev = value[i-1]
                if prev.startswith("--") and _kind(prev[2:]) and not (isinstance(item, str) and item.startswith("--")):
                    label = prev[2:]
                elif len(value) == 2 and _kind(prev):
                    label = prev
            items.append(_walk(item, counts, field=label, cookie_fields=cookie_fields))
        return tuple(items) if isinstance(value, tuple) else items
    return value
