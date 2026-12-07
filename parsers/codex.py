"""Decode Codex rollouts and the read-only desktop projection of compacted history."""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from pipeline.redaction import redact_text
from parsers.common import finish_step, make_step, make_turn, usage, visible_payload
from parsers._transcript import add_text, decision_gate, resolve_gate

try:
    from compression import zstd
except ImportError:  # 3.10–3.13 can use the system zstd executable.
    zstd = None

UTC = timezone.utc
_NOISE_TAG = re.compile(r'^\s*<(environment_context|subagent_notification|task-notification|'
                        r'codex_delegation|recommended_plugins|turn_aborted|system-reminder|'
                        r'heartbeat|goal_context|skill|in-app-browser-context|preview-annotation-context|permissions instructions)\b', re.I)
_AGENT_FILE = re.compile(r'^\s*# AGENTS\.md instructions\b[^\n]*\n\s*<INSTRUCTIONS>', re.I)
_ATTACHMENT = re.compile(r'^## [^\n]*?:\s*((?:/|~/)[^\n]+)$', re.M)
_NATIVE_STEPS = {'commandexecution', 'filechange', 'mcptoolcall', 'dynamictoolcall',
                 'collabagenttoolcall', 'websearch', 'imageview', 'imagegeneration', 'sleep'}


def _stamp(value):
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(value / (1000 if value >= 10**11 else 1), UTC)
        else:
            dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return dt.replace(tzinfo=dt.tzinfo or UTC).astimezone(UTC).isoformat(timespec='microseconds')
    except (TypeError, AttributeError, ValueError, OverflowError, OSError):
        return None


def _source_class(meta):
    source = str(meta.get('source') or '').lower()
    kind = str(meta.get('thread_source') or '').lower()
    if 'subagent' in source or kind in ('subagent', 'guardian_review'):
        return 'subagent'
    if kind == 'automation':
        return 'automation'
    return None


class _DecoderFailure(OSError):
    """Stable reason suitable for a coverage report, without paths or stderr."""


class _DecoderOutput(io.RawIOBase):
    """Check a streaming decoder at natural EOF, even when it produced zero bytes."""
    def __init__(self, process):
        self.process = process

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.process.stdout.readinto(buffer)
        if size == 0 and self.process.wait() != 0:
            raise _DecoderFailure('decoder_process_failed')
        return size


def _record_read_error(errors, stage, path, error):
    compressed = path.suffix == '.zst'
    if isinstance(error, _DecoderFailure):
        reason = error.args[0]
    elif isinstance(error, PermissionError):
        reason = 'permission_denied'
    elif isinstance(error, FileNotFoundError):
        reason = 'file_not_found'
    elif isinstance(error, EOFError) and compressed:
        reason = 'invalid_compressed_data'
    elif isinstance(error, ValueError):
        reason = 'invalid_json'
    else:
        reason = 'io_error'
    counts = errors.setdefault(stage, {}).setdefault('zst' if compressed else 'jsonl', {})
    counts[reason] = counts.get(reason, 0) + 1


@contextmanager
def _stream(path):
    if path.suffix != '.zst':
        with path.open('rb') as stream:
            yield stream
    elif zstd is not None:
        try:
            with zstd.open(path, 'rb') as stream:
                yield stream
        except zstd.ZstdError as exc:
            raise _DecoderFailure('invalid_compressed_data') from exc
    else:
        binary = shutil.which('zstd')
        if not binary:
            raise _DecoderFailure('decoder_unavailable')
        # Open the input ourselves so source permission errors remain identifiable.
        with path.open('rb') as source, subprocess.Popen([binary, '-dqc'], stdin=source,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0) as proc:
            try:
                with io.BufferedReader(_DecoderOutput(proc)) as data:
                    yield data
            finally:
                proc.stdout.close()
                if proc.poll() is None:
                    # A successful metadata probe can stop after its first record.
                    proc.terminate()


def _meta(path):
    with _stream(path) as stream:
        for _, line in zip(range(3), stream):
            record = json.loads(line)
            if record.get('type') == 'session_meta':
                payload = record['payload']
                return {k: payload[k] for k in ('id', 'session_id', 'cwd', 'timestamp', 'source',
                        'thread_source', 'forked_from_id') if k in payload}
    return {}


def _strip_auto_prefix(s):
    # Some versions concatenate an auto-loaded block, environment, and user
    # request in one text item. Remove only leading, bounded harness blocks.
    while True:
        if _AGENT_FILE.match(s):
            pos = s.find('</INSTRUCTIONS>')
            if pos < 0:
                return ''
            s = s[pos + len('</INSTRUCTIONS>'):].lstrip()
        elif tag := _NOISE_TAG.match(s):
            close = '</' + tag[1] + '>'
            pos = s.lower().find(close.lower())
            if pos < 0:
                return ''
            s = s[pos + len(close):].lstrip()
        else:
            return s


_AMBIENT_BROWSER = re.compile(r'<in-app-browser-context\b[^>]*>[\s\S]*?</in-app-browser-context>', re.I)
_REQUEST_HEADING = re.compile(r'(?m)^## My request(?: for Codex)?:[ \t]*\r?\n?')
_COMMENT_HEADER = re.compile(r'(?m)^## User Comment \d+[ \t]*$')
_IMAGE_NOTE = re.compile(r'(?m)^The next image shows (?:PDF page|the annotated|a screenshot|Comment \d+)[^\n]*$')


def _parse_comment_envelope(envelope):
    """Separate client browser/diff annotation headers from the human's comment and request."""
    if envelope.startswith("# Browser comments:"):
        kind = "browser_comment"
    elif envelope.startswith("# Diff comments:"):
        kind = "diff_comment"
    else:
        return None
    cleaned = _AMBIENT_BROWSER.sub("", envelope)
    req_match = _REQUEST_HEADING.search(cleaned)
    header_part = cleaned[:req_match.start()] if req_match else cleaned
    tail = cleaned[req_match.end():] if req_match else ""
    tail = _IMAGE_NOTE.sub("", tail).strip()
    matches = list(_COMMENT_HEADER.finditer(header_part))
    if not matches:
        return None
    fields, submitted, paths = [], [], []
    for idx, match in enumerate(matches):
        block = header_part[match.end():matches[idx + 1].start() if idx + 1 < len(matches) else len(header_part)]
        marker = re.search(r'(?m)^Comment:[ \t]*\r?\n?', block)
        if not marker:
            return None
        meta_lines = block[:marker.start()].splitlines()
        comment = _IMAGE_NOTE.sub("", block[marker.end():]).strip()
        meta = {}
        for line in meta_lines:
            if ":" not in line:
                continue
            k, _, v = line.partition(":")
            k, v = k.strip().lower(), v.strip()
            if k == "file":
                meta["file"] = v
            elif k == "page url":
                meta["page_url"] = v
            elif k in ("target", "annotation target"):
                meta["target"] = v
            elif k == "target selector":
                meta["selector"] = v
            elif k == "target path":
                meta["target_path"] = v
            elif k == "selected text":
                meta["quoted_text"] = v
            elif k in ("artifact path", "pdf path"):
                meta["artifact_path"] = v
                if v.startswith(("/", "~/")):
                    paths.append(v)
            elif k == "pdf page":
                meta["pdf_page"] = v
        entry = dict(kind=kind, comment=comment, **meta)
        fields.append(entry)
        if comment:
            submitted.append(comment)
    if tail:
        submitted.append(tail)
    return "\n".join(submitted), fields, paths


def _structured_submission(text):
    """Decode only native UI envelopes. A malformed envelope remains intact."""
    envelope = text.lstrip()
    parsed = _parse_comment_envelope(envelope)
    if parsed is not None:
        return parsed
    if envelope.startswith(("# Files mentioned by the user:", "# Applications mentioned by the user:")):
        req_match = _REQUEST_HEADING.search(envelope)
        if req_match:
            head = envelope[:req_match.start()]
            extra = _ATTACHMENT.findall(head) if envelope.startswith("# Files mentioned by the user:") else []
            body = _AMBIENT_BROWSER.sub("", envelope[req_match.end():])
            return body, [], extra
    if envelope.startswith("<send_user_message_question_reply>"):
        tag = "send_user_message_question_reply"
    elif envelope.startswith("# Response annotations:") and "<response-annotations>" in envelope:
        tag = "response-annotations"
    else:
        return text, [], []
    start = envelope.index("<" + tag + ">") + len(tag) + 2
    end = envelope.find("</" + tag + ">", start)
    if end < 0:
        return text, [], []
    try:
        entries = json.loads(envelope[start:end])
    except ValueError:
        return text, [], []
    if not isinstance(entries, list) or not all(isinstance(x, dict) for x in entries):
        return text, [], []
    fields, submitted = [], []
    for item in entries:
        if tag == "send_user_message_question_reply":
            if not isinstance(item.get("question"), str) or not isinstance(item.get("answer"), str):
                return text, [], []
            fields.append(dict(kind="question_answer", question=item["question"], answer=item["answer"],
                               question_id=item.get("questionItemId"), question_role="assistant", answer_role="human"))
            submitted.append(item["answer"])
        else:
            if not isinstance(item.get("text"), str):
                return text, [], []
            field = dict(kind="annotation", quoted_text=item["text"], target=item.get("source"),
                         annotation_id=item.get("id"), comment=item.get("annotation"))
            fields.append(field)
            if isinstance(field["comment"], str):
                submitted.append(field["comment"])
    tail = envelope[end + len(tag) + 3:].lstrip()
    if tag == "response-annotations":
        tail = re.sub(r"^## My request(?: for Codex)?:[ \t]*\r?\n?", "", tail)
    if tail.strip():
        submitted.append(tail)
    return "\n".join(submitted), fields, []


def _user(it, modern, imported=False):
    blocks = it.get('content', [])
    if isinstance(blocks, str):
        blocks = [{'type': 'text', 'text': blocks}]
    kinds = (it.get('internal_chat_message_metadata_passthrough') or {}).get('content_item_kinds') or []
    texts, paths, images = [], [], 0
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            continue
        if i < len(kinds) and not str(kinds[i]).startswith(('user.', 'user_')):
            continue
        kind = str(b.get('type', '')).lower().replace('_', '')
        if kind in ('text', 'inputtext'):
            s = b.get('text', '')
            if isinstance(s, str) and (s := _strip_auto_prefix(s)):
                texts.append(s)
                if s.lstrip().startswith('# Files mentioned by the user:'):
                    paths.extend(_ATTACHMENT.findall(s.split('## My request', 1)[0]))
        elif kind in ('image', 'inputimage', 'localimage', 'imageurl'):
            images += 1
            if isinstance(b.get('path'), str):
                paths.append(b['path'])
        elif kind in ('file', 'inputfile', 'localfile', 'document', 'mention', 'skill'):
            path = b.get('path') or b.get('file_path') or b.get('filename')
            if isinstance(path, str):
                paths.append(path)
    text = '\n'.join(texts)
    raw_text = text
    if imported:
        # The external-agent converter spells unsupported image blocks as text;
        # the same words in a genuine native human prompt have no such meaning.
        sentinel = '[external unsupported block: image]'
        images += text.count(sentinel)
        if sentinel in text:
            text = text.replace(sentinel, '').strip()
        text = re.sub(r'(?m)^\s*\[Request interrupted by user(?: for tool use)?\]\s*$', '', text)
        text = re.sub(r'<local-command-(stdout|caveat)>.*?</local-command-\1>', '', text, flags=re.S)
    text = re.sub(r'^[ \t]*\r?\n?## My request(?: for Codex)?:[ \t]*\r?\n?', '', text)
    text, fields, extra_paths = _structured_submission(text)
    if extra_paths:
        paths.extend(extra_paths)
    if text.strip() or paths or images or fields:
        return dict(text=text, raw_text=raw_text, image_count=images, attached_files=list(dict.fromkeys(paths)),
                    answer_parts=fields, source_text_parts=texts,
                    message_id=it.get('client_id') or it.get('clientId') or it.get('id'),
                    item_id=it.get('id'), modern=modern)
    return None


def _assistant(it):
    if isinstance(it.get('text'), str):
        return it['text']
    parts = it.get('content') or []
    if isinstance(parts, str):
        return parts
    return '\n'.join(b['text'] for b in parts if isinstance(b, dict) and isinstance(b.get('text'), str)
                     and b.get('type') not in {'reasoning', 'thinking', 'redacted_thinking'})


def _arg(value):
    if isinstance(value, str) and value.lstrip().startswith('{'):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def _native_step(it, kind, ts, cwd):
    name, args = it.get('tool') or kind, it.get('arguments') or {}
    if kind == 'commandexecution':
        cmd = it.get('command', '')
        if isinstance(cmd, str):
            try:
                parts = shlex.split(cmd)
            except ValueError:
                parts = []
        else:
            parts = cmd or []
        if len(parts) >= 3 and os.path.basename(parts[0]) in ('sh', 'zsh', 'bash') and 'c' in parts[1]:
            cmd = parts[2]
        elif isinstance(cmd, list):
            cmd = shlex.join(cmd)
        name, args = 'exec_command', {'cmd': cmd}
    elif kind == 'filechange':
        name = 'apply_patch'
    elif kind == 'imageview':
        name, args = 'view_image', {'path': it.get('path')}
    elif kind == 'websearch':
        name, args = 'web_search', {'query': it.get('query') or ''}
    step = make_step(name, args, ts, it.get('cwd') or cwd, it.get('id'))
    if kind == 'filechange':
        changes = it.get('changes') or []
        if isinstance(changes, dict):
            changes = [dict(v, path=k) for k, v in changes.items() if isinstance(v, dict)]
        written = []
        for change in changes:
            if not isinstance(change, dict):
                continue
            what = change.get('kind') or change
            if isinstance(what, str):
                tag = what
            else:
                tag = what.get('type') or next(iter(what), '')
            # Creation/update only. A deletion does not maintain a reusable asset.
            if str(tag).lower() in ('delete', 'remove'):
                continue
            p = (what.get('move_path') if isinstance(what, dict) else None) or change.get('path')
            if isinstance(p, str):
                written.append(os.path.normpath(os.path.join(cwd, p)))
        step.update(write_paths=list(dict.fromkeys(written)), target_paths=list(dict.fromkeys(written)),
                    is_write=bool(written), summary='apply_patch ' + redact_text(' '.join(written))[:500])
    status = str(it.get('status') or '').lower()
    code = it.get('exitCode', it.get('exit_code'))
    inner_error = isinstance(it.get('result'), dict) and bool(it['result'].get('isError'))
    failed = (status in {'failed', 'error', 'declined', 'cancelled', 'interrupted', 'aborted'}
              or code not in (None, 0) or it.get('success') is False or bool(it.get('error')) or inner_error)
    receipt = {k: it[k] for k in ('aggregatedOutput', 'aggregated_output', 'output', 'stdout', 'stderr',
                                  'result', 'results', 'error', 'exitCode', 'exit_code') if it.get(k) is not None}
    if kind == 'filechange':
        step["arguments"] = visible_payload(it.get("changes"))
    if failed or status in {'completed', 'success', 'succeeded'} or code == 0 or (kind == 'websearch' and it.get('results') is not None):
        finish_step(step, receipt or None, failed)
    elif receipt:
        step['result'] = visible_payload(receipt)
    return step


def _counts(val):
    """Codex input includes cached input. Reasoning is already included in output."""
    if not isinstance(val, dict) or not isinstance(val.get('total_tokens'), int):
        return None
    total = val['total_tokens']
    inp, out = val.get('input_tokens'), val.get('output_tokens')
    cached, write = val.get('cached_input_tokens'), val.get('cache_write_input_tokens', 0)
    if all(isinstance(n, int) for n in (inp, cached, write, out)) and inp >= cached + write and inp + out == total:
        return (inp - cached - write, cached, write, out, total)
    return (None, None, None, None, total)


def _usage_events(delta, last, model, timestamp):
    """Only the last response is evidence for a single model and request tier.

    A cumulative jump can include older responses. Attribute its current response
    only when the two sets of counters reconcile, preserving the residual.
    """
    def entry(values, model_name, single):
        return dict(**usage(*values, is_exact_split=values[0] is not None),
                    model_name=model_name, timestamp=timestamp, is_single_request=single)

    if not last or not 0 < last[-1] <= delta[-1]:
        return [entry(delta, None, False)]
    # Where both counters report a breakdown, the final response must fit
    # component by component. Otherwise its share of the jump is ambiguous.
    if last[0] is not None and delta[0] is not None:
        if any(a < b for a, b in zip(delta, last)):
            return [entry(delta, None, False)]
        remainder = tuple(a - b for a, b in zip(delta, last))
    else:
        remainder = (None, None, None, None, delta[-1] - last[-1])
    if not remainder[-1]:
        return [entry(delta if delta[0] is not None else last, model, True)]
    return [entry(remainder, None, False), entry(last, model, True)]


class _Conversation:
    """Join the desktop projection and wire observations within their native turns."""
    def __init__(self, cwd, model, imported=False):
        self.cwd, self.model = cwd, model
        self.imported = imported
        self.events = []
        self.turn = ''
        self.models = {}
        self.native_starts = {}
        self.run_openings = defaultdict(set)
        self.run_closings = defaultdict(set)
        self.call_owners = defaultdict(set)
        self.outputs_without_start = []
        self.approval_modes = defaultdict(set)
        self.response_context = None
        self.open_calls = {}
        self.step_ids = {}
        self.item_ids = set()
        self.seen_usage = None
        self.unattributed = []
        self.unallocated_usage_events = []
        self.unassigned_steps = []
        self.unassigned_messages = []
        self.controls = []
        self.locator = None
        self.partial = False
        self.read_gap = False
        self.gap_positions = set()
        self.counter_crosses_gap = False
        self.uncertain_owner_runs = set()

    def mark_read_gap(self):
        # An unread record may have started another run. Explicit item and call
        # IDs still identify their owners, but the previous implicit run cannot.
        self.partial = self.read_gap = True
        self.gap_positions.add(len(self.events))
        self.counter_crosses_gap = True
        self.turn = ''
        self.response_context = None

    def event(self, kind, value, ts, native=None):
        if ts:
            owner = native or self.turn or (None if self.read_gap else '')
            self.events.append((owner, kind, value, ts, self.locator))

    def item(self, it, ts, end, native, *, observed_start=False):
        kind = str(it.get('type', '')).lower().replace('_', '')
        if kind == 'extension':
            kind = str(it.get('kind', '')).lower().replace('_', '')
        key = (native, kind, it.get('id'))
        if key[-1] and key in self.item_ids:
            return
        self.item_ids.add(key)
        if kind == 'usermessage':
            user = _user(it, True, self.imported and native.startswith('external-import-turn-'))
            if user:
                self.event('user', user, ts, native)
        elif kind == 'agentmessage':
            turn_id = native or self.turn
            self.response_context = (turn_id, self.models.get(turn_id))
            self.event('assistant', (_assistant(it), True, it.get('id'), it.get('phase')), end or ts, native)
        elif kind in _NATIVE_STEPS:
            if it.get('id') and native:
                self.call_owners[it['id']].add(native)
                if len(self.call_owners[it['id']]) > 1:
                    return
            step = _native_step(it, kind, ts, self.cwd)
            step['start_observed'] = observed_start
            if end:
                step['ended_at'] = end
            known = self.step_ids.get(it.get('id'))
            if known and it.get('id'):
                # A projected item and its wire envelope describe the same call.
                if it.get('arguments') is None and kind not in {'commandexecution','filechange'}:
                    step.pop('arguments', None)
                known.update(step, timestamp=known['timestamp'], start_observed=known.get('start_observed') or observed_start)
                known['_native_owner'] = native
            else:
                self.event('step', step, ts, native)
                self.step_ids[it.get('id')] = step
            # In code mode the outer JS tool is transport for these child actions.
            for _, (name, outer) in self.open_calls.items():
                if name == 'exec':
                    outer['_expanded'] = True
            self.event('activity', None, end or ts, native)

    def response(self, it, ts):
        kind = it.get('type')
        if kind == 'message':
            if it.get('role') == 'user':
                user = _user(it, False, self.imported and self.turn.startswith('external-import-turn-'))
                if user:
                    self.event('user', user, ts)
            elif it.get('role') == 'assistant':
                self.response_context = (self.turn, self.models.get(self.turn))
                self.event('assistant', (_assistant(it), False, it.get('id'), it.get('phase')), ts)
            return
        key = it.get('call_id') or it.get('id')
        if kind in ('function_call', 'custom_tool_call'):
            self.response_context = (self.turn, self.models.get(self.turn))
            if key and self.turn:
                self.call_owners[key].add(self.turn)
            if key and key in self.step_ids:
                return
            name = it.get('name') or 'unknown'
            args = _arg(it.get('arguments', it.get('input', {})))
            step = make_step(name, args, ts, self.cwd, key)
            step['start_observed'] = True
            step['_native_owner'] = self.turn
            self.open_calls[key] = (name, step)
            self.step_ids[key] = step
            self.event('step', step, ts)
        elif kind in ('function_call_output', 'custom_tool_call_output'):
            call = self.open_calls.pop(key, None)
            if len(self.call_owners.get(key, ())) > 1:
                return
            if call:
                call[1]['ended_at'] = ts
                if self.locator:
                    call[1]['result_locator'] = self.locator
                if call[1]['outcome'] == 'unknown':
                    finish_step(call[1], it.get('output'))
                elif it.get('output') is not None:
                    call[1]['result'] = visible_payload(it['output'])
                self.event('activity', None, ts, call[1].get('_native_owner'))
            elif key not in self.step_ids or not key:
                self.outputs_without_start.append((key, self.turn, ts))
        elif kind in ('web_search_call', 'image_generation_call'):
            self.item(dict(it, type={'web_search_call':'websearch', 'image_generation_call':'imagegeneration'}[kind]),
                      ts, ts, self.turn)

    def cumulative(self, val, last_response, ts, native_turn=None, response_model=None):
        now = _counts(val)
        if now is None:
            return
        before = self.seen_usage
        # token_count can replay an older cumulative total a few events after
        # token_usage_record. A downward jump is not a new spend. Both fields
        # are lifetime thread counters and only a new high-water mark is billed.
        if before is not None and now[-1] <= before[-1]:
            if (now[-1] < before[-1] and now[-1] > 0 and isinstance(last_response, dict)
                    and now[-1] == last_response.get('total_tokens')):
                # Some old clients restart the counter mid-rollout. Equality to
                # this single response explicitly identifies the new series.
                before = None
            else:
                return
        if before is None:
            delta = now
        else:
            delta = tuple(None if a is None or b is None else a-b for a,b in zip(now, before))
        self.seen_usage = now
        if delta[-1] > 0:
            if any(n is None or n < 0 for n in delta[:-1]):
                delta = (None, None, None, None, delta[-1])
            owner = native_turn or self.turn
            # Older token_count echoes carry no turn or model. A nearby context
            # change alone doesn't prove that a recovered response belongs to it.
            if response_model or native_turn:
                model = response_model or self.models.get(owner)
            elif self.response_context == (owner, self.models.get(owner)):
                model = self.response_context[1]
            else:
                model = None
            events = _usage_events(delta, _counts(last_response), model, ts)
            # A steering input can make the human owner ambiguous while the native
            # run and its start still bound the request for historical pricing.
            lower = self.native_starts.get(owner)
            if lower and lower <= ts and (native_turn or self.response_context == (owner, model)):
                for event in events:
                    if event.get('is_single_request') and event.get('model_name'):
                        event['request_not_before'] = lower
            if self.counter_crosses_gap:
                # The delta can cover work by several people on either side of
                # the unread records. Keep the provider's total at session level.
                self.unattributed.append(delta)
                self.unallocated_usage_events.extend(events)
                self.counter_crosses_gap = False
            else:
                self.event('usage', (delta, events), ts, owner)

    def ingest(self, o):
        record, it = o.get('type'), o.get('payload') or {}
        ts = _stamp(o.get('timestamp'))
        if not isinstance(it, dict) or not ts:
            return
        kind = it.get('type')
        if record == 'turn_context' or (record == 'event_msg' and kind in ('task_started','turn_started')):
            self.turn = it.get('turn_id') or self.turn
            if record == 'turn_context' and self.turn:
                policy = it.get('approval_policy')
                self.approval_modes[self.turn].add(policy if isinstance(policy, str) else 'unknown')
            if record == 'event_msg' and it.get('turn_id'):
                started = _stamp(it.get('started_at_ms') or it.get('started_at'))
                self.run_openings[self.turn].add(started or ts)
                if started and started <= ts:
                    self.native_starts[self.turn] = min(started, self.native_starts.get(self.turn, started))
            if it.get('model'):
                self.models[self.turn] = it['model']
        elif record == 'event_msg' and kind == 'item_completed':
            self.item(it.get('item') or {}, _stamp(it.get('started_at_ms')) or ts,
                      _stamp(it.get('completed_at_ms')) or ts, it.get('turn_id') or self.turn,
                      observed_start=it.get('started_at_ms') is not None)
        elif record == 'response_item':
            self.response(it, ts)
        elif record == 'event_msg' and kind == 'token_count':
            info = it.get('info') or {}
            self.cumulative(info.get('total_token_usage'), info.get('last_token_usage'), ts)
        elif record == 'token_usage_record':
            self.cumulative(it.get('thread_token_usage'), it.get('usage'), ts,
                            it.get('turn_id'), it.get('model'))
        elif record == 'event_msg' and kind in ('task_complete','turn_complete','turn_aborted'):
            finished = _stamp(it.get('completed_at')) or ts
            if it.get('turn_id'):
                self.run_closings[it['turn_id']].add(max(finished, ts))
            self.event('completed', (kind, it.get('last_agent_message')), finished, it.get('turn_id'))
            if kind == 'turn_aborted':
                reason = it.get('reason')
                explicit_user = reason in ('user_cancelled','user_canceled','user_interrupted') or it.get('by_user') is True
                self.controls.append(dict(kind='turn_aborted', reason=reason, actor='human' if explicit_user else 'unknown',
                                          native_turn_id=it.get('turn_id') or self.turn, timestamp=finished,
                                          source_locator=self.locator))
        elif record == 'event_msg' and kind in ('exec_approval_request', 'apply_patch_approval_request',
                                                 'exec_approval_response', 'apply_patch_approval_response'):
            self.controls.append(dict(kind=kind, timestamp=ts, call_id=it.get('call_id'),
                                      decision=it.get('decision'), actor='human' if it.get('by_user') is True else 'unknown',
                                      native_turn_id=it.get('turn_id') or self.turn, source_locator=self.locator))
        elif record == 'event_msg' and kind == 'user_message':
            # Older rollouts provide an echo. Prefer it over untyped response envelopes.
            b = [dict(type='text', text=it.get('message') or '')]
            b.extend(dict(type='image') for _ in it.get('images') or [])
            b.extend(dict(type='local_image', path=p) for p in it.get('local_images') or [])
            u = _user(dict(content=b, id=it.get('id')), True)
            if u:
                u['echo'] = True
                self.event('user', u, ts)

    def build(self):
        # The wire, UI echo and projected item are separate protocol observations.
        # Reconcile them one-to-one within the same native turn. Codex wire
        # renderings can wrap the typed text with separate image/caption blocks.
        groups = defaultdict(lambda: [[], [], []])
        for index,(n,kind,val,ts,_) in enumerate(self.events):
            if kind == 'user':
                rank = 1 if val.get('echo') else 0 if val['modern'] else 2
                groups[n][rank].append((index,val,ts))
        skip, aliases = set(), defaultdict(list)
        for native, views in groups.items():
            preferred = []
            for view in views:
                available = preferred.copy()
                new = []
                for index, v, ts in view:
                    candidates = []
                    for candidate in available:
                        j, other, when = candidate
                        same_id = v['message_id'] and v['message_id'] == other['message_id']
                        if (v.get('independent_projection') or other.get('independent_projection')) and not same_id:
                            continue
                        same_text = v['text'] == other['text'] or v.get('raw_text') == other.get('raw_text')
                        same_block = native and (other['text'] in v['source_text_parts']
                                                 or v['text'] in other['source_text_parts']
                                                 or other.get('raw_text') in v['source_text_parts']
                                                 or v.get('raw_text') in other['source_text_parts'])
                        same_native_blocks = native and v['image_count'] == other['image_count'] and (
                            (len(v['source_text_parts']) > 1 and ''.join(v['source_text_parts']) in (other['text'], other.get('raw_text')))
                            or (len(other['source_text_parts']) > 1 and ''.join(other['source_text_parts']) in (v['text'], v.get('raw_text'))))
                        if not (same_id or same_text or same_block or same_native_blocks):
                            continue
                        gap = abs((datetime.fromisoformat(ts) - datetime.fromisoformat(when)).total_seconds())
                        if same_id or native or gap <= 1:
                            candidates.append((not same_id, not same_text, gap, abs(j-index), j, candidate))
                    if candidates:
                        matched = min(candidates)[-1]
                        available.remove(matched)
                        skip.add(index)
                        if v['message_id']:
                            aliases[matched[0]].append(v['message_id'])
                    else:
                        new.append((index,v,ts))
                preferred.extend(new)
        projected_texts = {(n, v[0]) for n, kind, v, _, _ in self.events if kind == 'assistant' and v[1]}
        turns, by_native, at_event, seen = [], defaultdict(list), {}, set()
        for index, (n, kind, val, ts, locator) in enumerate(self.events):
            if kind != 'user' or index in skip:
                continue
            uid = val['message_id']
            if uid and (n, uid) in seen:
                continue
            if uid:
                seen.add((n, uid))
            turn = make_turn(ts, val['text'], self.models.get(n) or self.model)
            turn.update(native_turn_id=n or None, user_message_id=uid, source_locator=locator,
                        image_count=val['image_count'], attached_files=val['attached_files'],
                        ended_at=ts, _counts=[])
            if val.get('answer_parts'):
                turn.update(answer_parts=val['answer_parts'], user_input_kind='structured_submission')
            if aliases[index]:
                turn['projection_message_ids'] = sorted(set(aliases[index]))
            turn['tool_history_status'] = 'partial' if self.partial else 'complete'
            turns.append(turn)
            by_native[n].append(turn)
            at_event[index] = turn

        if self.gap_positions:
            wire_inputs = [i for i,t in at_event.items() if (t.get('source_locator') or {}).get('table') != 'thread_items']
            for position in self.gap_positions:
                next_input = bisect_left(wire_inputs, position)
                if next_input < len(wire_inputs):
                    at_event[wire_inputs[next_input]]['context_before_anchor'] = {'status':'unresolved_rollout_gap'}

        current = None
        conflicts = {key: sorted(owners) for key, owners in self.call_owners.items() if len(owners) > 1}
        conflicting_runs = {run for owners in conflicts.values() for run in owners}
        for index, (n, kind, val, ts, locator) in enumerate(self.events):
            if kind == 'user':
                if index in at_event:
                    current = at_event[index]
                continue
            if kind == 'step' and val.pop('_expanded', False):
                continue
            if kind == 'step':
                n = val.pop('_native_owner', None) or n
                possible_runs = conflicts.get(val.get('call_id'))
                if possible_runs:
                    val.update(run_boundary_conflict=True, candidate_native_turn_ids=possible_runs, source_locator=locator)
                    val.pop('native_turn_id', None)
                    self.unassigned_steps.append(val)
                    continue
                if n:
                    val['native_turn_id'] = n
                if locator:
                    val['source_locator'] = locator
            candidates = by_native.get(n, []) if n else []
            if n in self.uncertain_owner_runs:
                owner = None
            elif n and len(candidates) == 1:
                owner = candidates[0]
            elif n:
                eligible = [t for t in candidates if t['timestamp'] <= ts]
                owner = eligible[0] if len(eligible) == 1 else None
            elif n is None:
                owner = None  # implicit run ownership was lost at a read error
            else:
                # A legacy wire stream without native turn identifiers declares order.
                owner = current
            if owner is None:
                if kind == 'usage':
                    delta, events = val
                    self.unattributed.append(delta)
                    self.unallocated_usage_events.extend(events)
                elif kind == 'step':
                    self.unassigned_steps.append(val)
                    for turn in candidates:
                        turn['tool_history_status'] = 'partial'
                elif kind == 'assistant':
                    body, native, mid, _ = val
                    if body and (native or (n, body) not in projected_texts):
                        self.unassigned_messages.append(dict(role='assistant', text=body, id=mid,
                                                             timestamp=ts, native_turn_id=n, source_locator=locator))
                continue
            if kind == 'step':
                owner['steps'].append(val)
            elif kind == 'usage':
                delta, events = val
                owner['_counts'].append(delta)
                owner.setdefault('usage_events', []).extend(events)
            elif kind == 'assistant':
                body, native, mid, phase = val
                if body and (native or (n, body) not in projected_texts):
                    add_text(owner, body, ts, mid)
                    owner['messages'][-1]['source_locator'] = locator
                    if phase == 'final_answer':
                        owner['completed_at'] = ts
                        owner['completion_evidence'] = 'final_answer'
            elif kind == 'completed':
                marker, final_text = val
                owner['completed_at'] = ts
                owner['completion_evidence'] = marker
                if isinstance(final_text,str) and final_text and not any(
                        m['text'] == final_text for m in owner.get('messages',[])):
                    add_text(owner,final_text,ts)
                    owner['messages'][-1]['source_locator'] = locator
            owner['ended_at'] = max(owner['ended_at'], ts)

        gate_by_call = {}
        for ctl in self.controls:
            kind = ctl['kind']
            n = ctl.get('native_turn_id')
            candidates = by_native.get(n, [])
            if len(candidates) != 1 or 'approval' not in kind:
                continue
            cid = ctl.get('call_id')
            if kind.endswith('_request'):
                gate = decision_gate(candidates[0], 'approval', cid, ctl['timestamp'],
                                     call_id=cid, locator=ctl.get('source_locator'))
                if cid:
                    gate_by_call[n,cid] = gate
            elif cid and (n,cid) in gate_by_call:
                resolve_gate(gate_by_call[n,cid], ctl['timestamp'], human=True if ctl.get('actor')=='human' else None,
                             decision=ctl.get('decision'), locator=ctl.get('source_locator'))
        complete_runs = self._complete_tool_runs()
        for t in turns:
            # A tool owned by this turn can finish after a steering message.
            t['ended_at'] = max([t['ended_at'], *(s['ended_at'] for s in t['steps'] if s.get('ended_at'))])
            t['duration_sec'] = round((datetime.fromisoformat(t['ended_at'])-datetime.fromisoformat(t['timestamp'])).total_seconds(), 6)
            counts = t.pop('_counts')
            if counts:
                t['usage'] = _sum_usage(counts)
            if not t.get('completed_at'):
                t['tool_history_status'] = 'partial'
            for step in t['steps']:
                tool = step['tool_name'].rsplit('.',1)[-1].lower()
                if tool in {'request_user_input', 'askuserquestion'} and step.get('timestamp'):
                    gate = decision_gate(t, 'question', step.get('call_id'), step['timestamp'],
                                         call_id=step.get('call_id'), locator=step.get('source_locator'))
                    resolve_gate(gate, step.get('ended_at'), locator=step.get('result_locator'))
            n = t.get('native_turn_id')
            if n:
                t['run_tool_history_status'] = 'complete' if n in complete_runs else 'partial'
            if n in conflicting_runs:
                t['tool_history_status'] = 'partial'
            # Only a complete native run in which the client explicitly disables
            # approval prompts can attest that no undisclosed UI approval interrupted it.
            if (n and self.approval_modes.get(n) == {'never'} and len(by_native[n]) == 1
                    and t['tool_history_status'] == 'complete'):
                t['autonomy_boundary_status'] = 'complete'
        return turns

    def _complete_tool_runs(self):
        if self.partial:
            return set()
        conflicts = {run for owners in self.call_owners.values() if len(owners) > 1 for run in owners}
        unknown, call_times, last_input = [], defaultdict(list), {}
        for key, run, when in self.outputs_without_start:
            if not key or key not in self.step_ids:
                if run:
                    conflicts.add(run)
                else:
                    unknown.append(when)
        for run, kind, value, when, _ in self.events:
            if kind not in ('step', 'user'):
                continue
            if not run:
                unknown.append(when)
            elif kind == 'user':
                last_input[run] = max(when, last_input.get(run, when))
            elif kind == 'step':
                call_times[run].append(when)
                if not value.get('call_id'):
                    conflicts.add(run)
        unknown.sort()
        complete = set()
        for run, starts in self.run_openings.items():
            ends = self.run_closings.get(run, ())
            if run in conflicts or len(starts) != 1 or len(ends) != 1:
                continue
            start, end = next(iter(starts)), next(iter(ends))
            i = bisect_left(unknown, start)
            if max(start, last_input.get(run, start)) > end or (i < len(unknown) and unknown[i] <= end):
                continue
            if all(start <= ts <= end for ts in call_times[run]):
                complete.add(run)
        return complete


def _sum_usage(counts):
    total = sum(x[-1] for x in counts)
    if all(x[0] is not None for x in counts):
        return usage(*(sum(col) for col in zip(*counts)))
    return usage(None, None, None, None, total, False)


def _read_rollout(path, convo, problems):
    with _stream(path) as f:
        # Pin the end of a live plain file at open. An unterminated last record is
        # never interpreted as a complete event.
        limit = os.fstat(f.fileno()).st_size if path.suffix != '.zst' else None
        consumed = 0
        for index, line in enumerate(f, 1):
            consumed += len(line)
            if limit is not None and consumed > limit:
                problems['rollout_grew_during_read'] += 1
                convo.mark_read_gap()
                break
            if not line.endswith(b'\n'):
                problems['unterminated_rollout_row'] += 1
                convo.mark_read_gap()
                break
            # Do not decode multi-megabyte encrypted reasoning, images in model
            # outputs, or context snapshots unrelated to the human-facing record.
            prefix = line[:240]
            if any(s in prefix for s in (b'"type":"world_state",', b'"type":"compacted",',
                    b'"type":"reasoning",', b'"type":"additional_tools",', b'"type":"session_meta",',
                    b'"type":"inter_agent_communication_metadata",')):
                continue
            try:
                o = json.loads(line)
            except (UnicodeError, ValueError):
                problems['malformed_rollout_rows'] += 1
                convo.mark_read_gap()
                continue
            if isinstance(o, dict):
                convo.locator = {'path': str(path), 'line': index}
                convo.ingest(o)


def _db(stack, path, table, needed, problems):
    if not path.exists():
        return None, set()
    try:
        conn = stack.enter_context(closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)))
        conn.row_factory = sqlite3.Row
        cols = {r[1] for r in conn.execute(f'pragma table_info({table})')}
        if needed <= cols:
            return conn, cols
        problems['unsupported_' + table + '_schema'] += 1
    except sqlite3.Error:
        problems['unreadable_' + table] += 1
    return None, set()


def _read_history(db, sid, cols, convo, problems):
    fields = [k for k in ('turn_id','item_json','created_at_ms','started_at_ms','completed_at_ms','rollout_ordinal') if k in cols]
    itemtypes = ('userMessage','agentMessage','commandExecution','fileChange','mcpToolCall','dynamicToolCall',
                 'collabAgentToolCall','webSearch','imageView','imageGeneration','sleep')
    query = ('select '+','.join(fields)+' from thread_items where thread_id=? and item_type in ('+
             ','.join('?' for _ in itemtypes)+') order by rollout_ordinal, rowid')
    for row in db.execute(query, (sid,*itemtypes)):
        values = dict(row)
        try:
            it = json.loads(row['item_json'])
        except (TypeError, ValueError):
            problems['malformed_history_items'] += 1
            convo.mark_read_gap()
            continue
        if not isinstance(it, dict):
            problems['malformed_history_items'] += 1
            convo.mark_read_gap()
            continue
        ts = _stamp(values.get('started_at_ms') or values.get('created_at_ms'))
        if not ts:
            problems['history_items_without_timestamp'] += 1
            convo.mark_read_gap()
            continue
        convo.locator = {'table':'thread_items', 'thread_id':sid, 'item_id':it.get('id'),
                         'turn_id':values.get('turn_id'), 'rollout_ordinal':values.get('rollout_ordinal')}
        convo.item(it, ts, _stamp(values.get('completed_at_ms')), values.get('turn_id') or '',
                   observed_start=values.get('started_at_ms') is not None)


def _user_ids(value):
    return {key for key in (value.get('message_id'), value.get('item_id')) if key}


def _recover_projected_inputs(wire, projection, path):
    """Add identifiable missing submissions before assigning any actions to people."""
    existing = defaultdict(list)
    activity = defaultdict(set)
    id_runs = defaultdict(set)
    assistant_ids = set()
    wire_ids = set()
    for run, kind, item, _, _ in wire.events:
        if kind == 'user':
            ids = _user_ids(item)
            existing[run].append(ids)
            wire_ids.update(ids)
            for key in ids:
                id_runs[key].add(run)
        else:
            activity[run].add(kind)
            if kind == 'assistant' and item[2]:
                assistant_ids.add(item[2])

    projected = defaultdict(set)
    for run, kind, item, _, _ in projection.events:
        if kind == 'user':
            ids = _user_ids(item)
            projected[run].update(ids)
            for key in ids:
                id_runs[key].add(run)
    counts = Counter()
    recovered_runs = set()
    predecessor = {}
    previous = None
    for index, event in enumerate(projection.events):
        if index in projection.gap_positions:
            previous = (None, set())
        run, kind, item, _, locator = event
        if kind != 'user':
            continue
        ids = _user_ids(item)
        key = (run, item.get('message_id'))
        predecessor[key] = previous
        previous = (run, ids)
        conflict = any(len(id_runs[key]) > 1 for key in ids)
        if ids & wire_ids and not conflict:
            counts['already_observed_inputs'] += 1
            continue
        # Different ID namespaces can describe the same submission. Within a
        # shared run require every wire view to match a native projected ID.
        # An unscoped wire input could also duplicate any proposed addition.
        if (not run or not ids or conflict or any(not n for n in existing)
                or any(not (known & projected[run]) for known in existing.get(run, ()))):
            counts['inputs_with_unresolved_identity'] += 1
            if run:
                wire.uncertain_owner_runs.add(run)
            continue
        item['independent_projection'] = True
        locator['path'] = str(path)
        wire.events.append(event)
        recovered_runs.add(run)
        wire_ids.update(ids)
        counts['recovered_inputs'] += 1

    # SQL and wire can render the same action with different item IDs. Import
    # a kind only where the wire has none for the run, including unscoped work.
    for event in projection.events:
        run, kind, item, _, locator = event
        if run in recovered_runs and kind in ('assistant', 'step') and not any(
                kind in activity.get(n, ()) for n in (run, '', None)):
            key = item[2] if kind == 'assistant' else item.get('call_id')
            if not key or (key in assistant_ids if kind == 'assistant' else key in wire.step_ids):
                continue
            locator['path'] = str(path)
            wire.events.append(event)
            counts['recovered_' + kind + '_events'] += 1
    return dict(counts), predecessor


def _order_recovery(turns, predecessor):
    """Accept preceding context across sources only when native projection IDs agree."""
    turns.sort(key=lambda t: t['timestamp'])
    previous = None
    for turn in turns:
        recovered = turn['source_locator'].get('table') == 'thread_items'
        anchor = predecessor.get((turn['native_turn_id'], turn['user_message_id']))
        if recovered and not previous and anchor:
            turn['context_before_anchor'] = {'status': 'unresolved_projection_predecessor'}
        gap = turn.get('context_before_anchor', {}).get('status') == 'unresolved_rollout_gap'
        if previous and (recovered or previous['source_locator'].get('table') == 'thread_items' or gap):
            prior_ids = {previous.get('user_message_id'), *previous.get('projection_message_ids', [])}
            if not (anchor and anchor[0] == previous['native_turn_id'] and prior_ids & anchor[1]):
                turn['context_before_anchor'] = {'status': 'unresolved_projection_predecessor'}
            elif gap:
                del turn['context_before_anchor']
        previous = turn


def parse(home: Path, audit: dict):
    yield from parse_root(Path(home)/'.codex', audit)


def parse_root(root: Path, audit: dict):
    stats, problems = Counter(), Counter()
    read_errors = {}
    ownership = {}
    registry = root/'external_agent_session_imports.json'
    if registry.is_file():
        try:
            for r in json.loads(registry.read_text())['records']:
                ownership[r['imported_thread_id']] = (Path(r['source_path']).stem, r.get('imported_at'), r.get('content_sha256'))
        except (ValueError, OSError, KeyError, TypeError):
            problems['unreadable_import_index'] += 1
    with ExitStack() as stack:
        state, cols = _db(stack,root/'state_5.sqlite','threads',{'id'},problems)
        hist, icols = _db(stack,root/'thread_history_1.sqlite','thread_items',
                           {'thread_id','item_type','item_json','rollout_ordinal','created_at_ms'},problems)
        wanted = [k for k in ('id','cwd','source','thread_source','model','created_at','created_at_ms',
                              'updated_at','updated_at_ms','name','title','tokens_used','rollout_path') if k in cols]
        indexed = {r['id']: dict(r) for r in state.execute('select '+','.join(wanted)+' from threads')} if state else {}
        stats['state_threads'] = len(indexed)
        traces = defaultdict(list)
        shard_aliases = set()
        for sub in ('sessions', 'archived_sessions'):
            for p in sorted((root/sub).rglob('*.jsonl*')):
                if not (p.name.endswith('.jsonl') or p.name.endswith('.jsonl.zst')):
                    continue
                m = re.search(r'([\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12})\.jsonl(?:\.zst)?$',p.name)
                sid = m[1] if m else None
                if sid not in indexed:
                    try:
                        header = _meta(p)
                    except (ValueError, OSError, EOFError) as exc:
                        _record_read_error(read_errors, 'header', p, exc)
                        problems['unreadable_rollout_header'] += 1
                        continue
                    authoritative = header.get('id') or header.get('session_id')
                    if sid and authoritative and sid != authoritative:
                        stats['rotated_rollout_shards'] += 1
                        shard_aliases.add(sid)
                    sid = authoritative or sid
                if sid:
                    traces[sid].append(p)
                else:
                    problems['rollout_without_id'] += 1
        projected = {r[0] for r in hist.execute('select distinct thread_id from thread_items')} if hist else set()
        # thread_history can project a second key equal to the shard filename.
        # Its items were just read under the ID attested by the wire records.
        projected -= shard_aliases
        inventory = []
        for sid in sorted(set(indexed)|set(traces)|projected):
            md = indexed.get(sid, {})
            headless = str(md.get('source') or '').strip('"').lower() == 'exec'
            if headless:
                stats['headless_exec'] += 1
            reason = _source_class(md)
            row = dict(session_id=sid, started_at=_stamp(md.get('created_at_ms') or md.get('created_at')), indexed=bool(md))
            inventory.append(row)
            if reason:
                row['status'] = reason
                stats[reason] += 1
                continue
            # A resumed thread may rotate to a new rollout filename UUID while
            # every session_meta.id and item.thread_id still names the original.
            # The date-prefixed filenames order these shards. A compressed and
            # plain file with the same basename contain the same logical shard.
            segments = {}
            for path in sorted(traces.get(sid, []), key=lambda p: (p.suffix=='.zst', str(p))):
                segments.setdefault(path.name.removesuffix('.zst'), path)
            files = [segments[name] for name in sorted(segments)]
            header = {}
            if files:
                try:
                    header = _meta(files[0])
                except (UnicodeError, ValueError, OSError, EOFError) as exc:
                    _record_read_error(read_errors, 'header', files[0], exc)
                    problems['unreadable_rollout_header'] += 1
            if not headless and str(header.get('source') or '').strip('"').lower() == 'exec':
                headless = True
                stats['headless_exec'] += 1
            reason = _source_class(header)
            if reason:
                row['status'] = reason
                stats[reason] += 1
                continue
            cwd = md.get('cwd') or header.get('cwd') or ''
            convo = _Conversation(cwd, md.get('model'), sid in ownership)
            turns, via = [], 'rollout'
            for p in files:
                try:
                    _read_rollout(p, convo, problems)
                except (OSError, EOFError) as exc:
                    _record_read_error(read_errors, 'body', p, exc)
                    legacy_type = 'OSError' if isinstance(exc, _DecoderFailure) else type(exc).__name__
                    problems['unreadable_rollout_' + legacy_type] += 1
                    convo.mark_read_gap()
            has_wire_users = any(kind == 'user' for _, kind, _, _, _ in convo.events)
            predecessor = {}
            if not has_wire_users and sid in projected:
                convo = _Conversation(cwd, md.get('model'), sid in ownership)
                convo.partial = True  # projection retains a subset of item types
                _read_history(hist, sid, icols, convo, problems)
                via = 'sqlite_history'
            elif convo.read_gap and sid in projected:
                projection = _Conversation(cwd, md.get('model'), sid in ownership)
                _read_history(hist, sid, icols, projection, problems)
                recovery, predecessor = _recover_projected_inputs(convo, projection, root/'thread_history_1.sqlite')
                row['partial_rollout_reconciliation'] = recovery
                stats['partial_rollouts_checked_against_sqlite'] += 1
                stats.update({'partial_rollout_' + key: n for key, n in recovery.items()})
                if recovery.get('recovered_inputs'):
                    via = 'rollout_with_sqlite_history'
            turns = convo.build()
            if via == 'rollout_with_sqlite_history':
                _order_recovery(turns, predecessor)
            row['started_at'] = row['started_at'] or _stamp(header.get('timestamp')) or (turns[0]['timestamp'] if turns else None)
            if not turns:
                row['status'] = 'headless_without_human_input' if headless else 'empty_or_no_human'
                stats[row['status']] += 1
                continue
            row['status'] = 'headless_candidate' if headless else 'human_candidate'
            stats['human_candidates'] += 1
            stats['via_' + via] += 1
            sess = dict(client='codex', session_id=sid, turns=turns, workspace_path=cwd, title=md.get('name') or md.get('title'),
                        started_at=turns[0]['timestamp'], ended_at=max(t['ended_at'] for t in turns), source_format=via, headless_exec=headless)
            sources = [str(p) for p in files] if via != 'sqlite_history' else []
            if via != 'rollout':
                sources.append(str(root/'thread_history_1.sqlite'))
            sess.update(source_paths=sources, source_path=sources[0], unassigned_steps=convo.unassigned_steps,
                        unassigned_messages=convo.unassigned_messages, control_events=convo.controls)
            if sid in ownership:
                sess['imported_from_id'], sess['imported_at'], sess['import_source_sha256'] = ownership[sid]
                for turn in turns:
                    turn['is_imported_replay'] = bool(re.fullmatch(r'external-import-turn-\d+',
                                                                   turn['native_turn_id'] or ''))
                stats['indexed_imports_with_body'] += 1
            if header.get('forked_from_id'):
                sess['forked_from_id'] = header['forked_from_id']
            unallocated = list(convo.unattributed)
            if not convo.seen_usage and isinstance(md.get('tokens_used'), int) and md['tokens_used']>0:
                unallocated.append((None,None,None,None,md['tokens_used']))
            if unallocated:
                sess['unallocated_usage'] = _sum_usage(unallocated)
                if convo.unallocated_usage_events:
                    sess['unallocated_usage_events'] = convo.unallocated_usage_events
            yield sess
    audit.update(status='available' if (indexed or traces or projected) else 'missing', counts=dict(stats),
                 warnings=dict(problems), rollout_read_errors=read_errors, inventory=inventory,
                 sqlite_mode='mode=ro&immutable=1 (excludes uncheckpointed WAL)',
                 usage_source='Differenced cumulative provider counters; cached input subtracted from input. '
                              'State aggregate fallback stays unallocated across turns.')
