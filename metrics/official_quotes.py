"""Read current first-party Standard USD token tables. These observations carry no past effective date."""
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from html.parser import HTMLParser
from urllib import request

URLS = {
    "openai": "https://developers.openai.com/api/docs/pricing.md",
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing.md",
    "moonshotai": "https://platform.kimi.ai/docs/pricing/chat",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing/",
}
MAX_BYTES = 4 * 1024 * 1024


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Official price endpoint redirected")


def _download(url):
    opener = request.build_opener(_NoRedirect)
    req = request.Request(url, headers={"User-Agent": "else-human-bench/pricing", "Accept-Encoding": "identity"})
    with opener.open(req, timeout=8) as response:
        if response.geturl() != url:
            raise ValueError("Unexpected official price endpoint")
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("Official price response was too large")
    return body.decode("utf-8-sig")


def _rate(cell):
    # Only exact dollar amounts qualify. Footnotes, ranges, currencies, blank
    # cells and other units require separate verification.
    m = re.fullmatch(r'\$(\d+(?:\.\d+)?)(?:\s*/\s*MTok)?', cell.strip(), re.I)
    if not m:
        raise ValueError("Expected a USD price per million tokens")
    return format((Decimal(m[1]) / 1_000_000).normalize(), "f")


def _section(page, heading):
    lines = page.splitlines()
    starts = [i for i,line in enumerate(lines) if line.strip() == heading]
    if len(starts) != 1:
        raise ValueError("Official pricing section missing or duplicated")
    level = len(heading.split()[0])
    after = lines[starts[0] + 1:]
    stop = next((i for i,s in enumerate(after) if re.match(r"^#{1," + str(level) + r"}\s",s)), len(after))
    return after[:stop]


def _table(lines, names):
    found = False
    for index,line in enumerate(lines):
        cells = [c.strip().lower() for c in line.strip().strip("|").split("|")]
        if cells != names:
            continue
        if found:
            raise ValueError("Ambiguous official pricing table")
        found = True
        for line in lines[index+2:]:
            if not line.strip().startswith("|"):
                break
            row = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(row) == len(names):
                yield row
    if not found:
        raise ValueError("Unrecognized official price columns")


def _record(results, model, prices):
    if model in results:
        raise ValueError("Conflicting official model rows")
    results[model] = prices


def _openai(page, catalog, _when):
    if "Prices per 1M tokens." not in page:
        raise ValueError("Missing OpenAI token unit")
    if "Short context: ≤272K input tokens. Long context: >272K input tokens." not in page:
        raise ValueError("Unverified OpenAI context breakpoints")
    block = _section(page, "### Standard pricing data")
    cols = ("input", "output", "cached input", "30m write", "12h write")
    names = ["model", *(f"{size} {col}" for size in ("short context","long context") for col in cols)]
    keys = ("prompt", "completion", "input_cache_read", "input_cache_write_30m", "input_cache_write_12h")
    result = {}
    for row in _table(block, names):
        slug = row[0].removesuffix(" (<272K context length)")
        model = "openai/" + slug
        if model not in catalog["models"]:
            continue
        # The table labels the regimes, but not all breakpoint thresholds.
        # Only use a threshold independently established for this specific SKU.
        past = catalog["models"][model]["periods"][-1]["pricing"]
        overrides = past.get("overrides", [])
        if len(overrides) != 1 or overrides[0].get("min_prompt_tokens") != 272000:
            continue
        try:
            short = {k:_rate(v) for k,v in zip(keys,row[1:6]) if v != "-"}
            long = {k:_rate(v) for k,v in zip(keys,row[6:]) if v != "-"}
        except ValueError:
            continue
        if not {"prompt","completion","input_cache_read"} <= short.keys() or short.keys() != long.keys():
            continue
        long["min_prompt_tokens"] = 272000
        _record(result, model, dict(short, overrides=[long]))
    return result


def _anthropic(page, catalog, _when):
    if "All prices are in USD." not in page or "Global routing (the default) uses standard pricing" not in page:
        raise ValueError("Unrecognized Claude region/currency")
    # Only these models currently have an explicit all-context rate and a
    # validated exact model spelling in the bundled historical sources.
    if not re.search(r"Claude 4\.6 and later models.*?1M token context window.*?at standard pricing", page):
        raise ValueError("Unconfirmed Claude context tiers")
    block = _section(page, "## Model pricing")
    cols = ["model","base input tokens","5m cache writes","1h cache writes","cache hits and refreshes","output tokens"]
    keys = ("prompt","input_cache_write","input_cache_write_1h","input_cache_read","completion")
    result = {}
    for row in _table(block, cols):
        label = re.fullmatch(r'Claude Opus (4\.[78])',row[0])
        if not label:
            continue
        matches = [key for key in catalog["models"] if key in {
            "anthropic/claude-opus-" + label[1], "anthropic/claude-opus-" + label[1].replace(".", "-")}]
        if len(matches) != 1:
            continue
        try:
            rates = {k:_rate(v) for k,v in zip(keys,row[1:])}
        except ValueError:
            continue
        _record(result, matches[0], rates)
    return result


def _moonshotai(page, catalog, _when):
    if "1 MTok = 1,000,000 tokens" not in page:
        raise ValueError("Missing Kimi token unit")
    result = {}
    for chunk in page.split("columns:[")[1:]:
        cols, sep, rows = chunk.partition("],rows:[[")
        if not sep or "]]})" not in rows:
            continue
        # The HTML supplies literal cells to Mintlify DocTable. Never execute
        # its JavaScript or infer a rate from surrounding explanatory prose.
        names = re.findall(r'(?:title|children):`(Model|Input|Output|Cached Input|5m writes|1h writes)`', cols)
        if names not in (["Model","Input","Output","Cached Input"], ["Model","Input","Output","Cached Input","5m writes","1h writes"]):
            continue
        keys = ("prompt","completion","input_cache_read","input_cache_write","input_cache_write_1h")[:len(names)-1]
        for row in rows.split("]]})",1)[0].split("],["):
            match = re.match(r'(?:_jsx\(_components\.a,\{href:`[^`]*`,children:)?`(kimi-[a-z0-9.-]+)`(?:\}\))?,',row)
            if not match:
                continue
            model = "moonshotai/" + match[1]
            if model not in catalog["models"]:
                continue
            cells = re.findall(r'`([^`]+)`', row[match.end():])
            if len(cells) != len(keys) or any("/ MTok" not in value for value in cells):
                continue
            try:
                rates = {k:_rate(v) for k,v in zip(keys,cells)}
            except ValueError:
                continue
            _record(result, model, rates)
    return result


class _HTMLTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self.rows = self.row = self.cell = None
        self.visible = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.rows = []
        elif tag == "tr" and self.rows is not None:
            self.row = []
        elif tag in ("th","td") and self.row is not None:
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td","th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None
        elif tag == "table" and self.rows is not None:
            self.tables.append(self.rows)
            self.rows = None

    def handle_data(self, data):
        self.visible.append(data)
        if self.cell is not None:
            self.cell.append(data)


def _deepseek(page, catalog, when):
    parser = _HTMLTables()
    parser.feed(page)
    body = " ".join(" ".join(parser.visible).split())
    schedule = ("Peak hours are 01:00 - 04:00 and 06:00 - 10:00 UTC, Monday through Friday, "
                "excluding Chinese public holidays.")
    if schedule not in body:
        raise ValueError("Unverified DeepSeek peak schedule")
    # The last 2026 Chinese national holiday was October 7. The currently
    # reviewed schedule supports the rest of 2026 only.
    date = when.astimezone(timezone(timedelta(hours=8))).date().isoformat()
    if not "2026-10-18" <= date < "2027-01-01":
        raise ValueError("Chinese holiday calendar needs verification for this date")
    model = "deepseek/deepseek-v4.1-flash-1017"
    if model not in catalog["models"]:
        return {}
    result = {}
    labels = {"1M INPUT TOKENS (CACHE HIT)":"input_cache_read", "1M INPUT TOKENS (CACHE MISS)":"prompt",
              "1M OUTPUT TOKENS":"completion"}
    for table in parser.tables:
        if ["MODEL VERSION","DeepSeek-V4.1-Flash-1017","DeepSeek-V4-Pro-0813"] not in table:
            continue
        if table[0] != ["MODEL","deepseek-flash(1)","deepseek-v4-pro"]:
            continue
        offpeak, peak = {}, {}
        for i,row in enumerate(table[:-1]):
            if row and row[0].startswith("PRICING("):
                row = row[1:]
            if len(row) != 4 or row[0] not in labels or row[1] != "OFF-PEAK":
                continue
            nextrow = table[i+1]
            if len(nextrow) != 3 or nextrow[0] != "PEAK":
                raise ValueError("Missing DeepSeek peak rate")
            key = labels[row[0]]
            if key in peak:
                raise ValueError("Duplicate DeepSeek rate")
            offpeak[key], peak[key] = _rate(row[2]), _rate(nextrow[1])
        if len(peak) == 3:
            overrides = [dict(utc_days=["monday","tuesday","wednesday","thursday","friday"],
                              utc_start=start,utc_end=end,**peak) for start,end in ((100,400),(600,1000))]
            _record(result, model, dict(offpeak, overrides=overrides))
    return result


READERS = {"openai":_openai, "anthropic":_anthropic, "moonshotai":_moonshotai, "deepseek":_deepseek}


def _same_tariff_basis(known, observation):
    if known.keys() != observation.keys():
        return False
    old, new = known.get("overrides", []), observation.get("overrides", [])
    conditions = {"min_prompt_tokens", "utc_start", "utc_end", "utc_days"}
    return len(old) == len(new) and all(
        a.keys() == b.keys() and all(a[k] == b[k] for k in conditions & a.keys())
        for a, b in zip(old, new)
    )


def fetch_quote(provider, catalog):
    url = URLS[provider]
    page = _download(url)
    observed_at = datetime.now(timezone.utc)
    found = READERS[provider](page, catalog, observed_at)
    models = {k:v for k,v in found.items()
              if _same_tariff_basis(catalog["models"][k]["periods"][-1]["pricing"], v)}
    if not models:
        raise ValueError(f"No verified current native prices found for {provider}")
    return {"source_url":url, "models":models, "observed_at":observed_at.isoformat()}
