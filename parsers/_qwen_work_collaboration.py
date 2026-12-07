"""Read the QwenWorkCN collaboration SDK's version-1, account-bound IM projection."""
import hashlib
import json
from datetime import datetime, timedelta, timezone

from ._journal import grouped_sessions, observed_until
from ._transcript import add_text, count
from .common import make_turn

_HUMAN = {"HUMAN", "PRINCIPAL_TYPE_HUMAN"}
_AGENT = {"DE", "AGENT", "PRINCIPAL_TYPE_DE", "PRINCIPAL_TYPE_AGENT"}
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _obj(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    return value if isinstance(value, str) and value.strip() else None


def _stamp(raw):
    ts = _obj(raw)
    sec, nanos = ts.get("seconds"), ts.get("nanos", 0)
    if type(sec) not in (str, int) or not str(sec).isascii() or not str(sec).isdigit() or len(str(sec)) > 11:
        return None
    if type(nanos) is not int or not 0 <= nanos < 1_000_000_000:
        return None
    try:
        return (_EPOCH + timedelta(seconds=int(sec), microseconds=nanos // 1000)).isoformat(timespec="microseconds")
    except OverflowError:
        return None


def _visible_content(part, depth=0):
    item = _obj(part)
    if depth > 5:
        return ""
    if item.get("type") == "text":
        return item.get("text") if isinstance(item.get("text"), str) else ""
    if item.get("type") == "content":
        values = item.get("content")
        values = values if isinstance(values, list) else [values]
        return "\n".join(_visible_content(v, depth + 1) for v in values)
    return ""


def _card_text(card):
    content = _text(card.get("content")) or _text(card.get("markdown"))
    if content is None:
        return None
    fmt = card.get("contentFormat")
    if fmt in (None, "", "CARD_CONTENT_FORMAT_UNSPECIFIED"):
        return content, None
    if fmt != "CARD_CONTENT_FORMAT_ACP_NDJSON_V1" or not content.endswith("\n"):
        return None
    output, native_session, prompts, terminal = [], None, 0, False
    for line in content.splitlines():
        try:
            event = _obj(json.loads(line))
        except ValueError:
            return None
        if event.get("jsonrpc") != "2.0" or event.get("error"):
            return None
        method = event.get("method")
        params = _obj(event.get("params"))
        update = _obj(params.get("update"))
        meta = _obj(update.get("_meta"))
        if (method in ("session/cancel", "_qwenwork/compression") or meta.get("content_blocked")
                or meta.get("compressed") or (method == "_qwenwork/notice" and params.get("code") == "CONTENT_TOO_LARGE")):
            return None
        sid = _text(params.get("sessionId"))
        if sid:
            if native_session and sid != native_session:
                return None
            native_session = sid
        if method == "session/prompt":
            prompts += 1
            if prompts > 1:
                return None
        stop = _obj(event.get("result")).get("stopReason")
        if not method and isinstance(stop, str):
            if stop in ("cancelled", "canceled"):
                return None
            terminal = True
        if method == "session/update" and update.get("sessionUpdate") == "agent_message_chunk" and not terminal:
            raw = update.get("content")
            output.extend(_visible_content(x) for x in (raw if isinstance(raw, list) else [raw]))
    answer = "".join(output)
    return (answer, native_session) if answer.strip() else None


def _denied(account, cid):
    key = json.dumps([cid, ""], ensure_ascii=False, separators=(",", ":"))
    attention = _obj(account.get("attention"))
    denied, grants = _obj(attention.get("denied")), _obj(attention.get("grants"))
    # SDK permission maps may use empty objects as markers (truthy in JavaScript).
    def marked(entry):
        return isinstance(entry, (dict, list)) or bool(entry)
    return marked(denied.get(key)) or (marked(_obj(account.get("removedConversations")).get(cid))
                                      and not marked(grants.get(key)))


def sessions(path, audit):
    if path.is_symlink():
        count(audit, "ignored_collaboration_links")
        return
    try:
        with path.open("rb") as stream:
            obj = json.load(stream)
    except (OSError, ValueError, UnicodeDecodeError, RecursionError):
        count(audit, "unreadable_collaboration_state")
        return
    if _obj(obj).get("version") != 1 or not isinstance(obj.get("accounts"), dict):
        count(audit, "unsupported_collaboration_state")
        return
    for account_id, account in sorted(obj["accounts"].items()):
        account = _obj(account)
        messages, cards = _obj(account.get("messages")), _obj(account.get("cards"))
        user_id = _text(account.get("userId"))
        if not user_id:
            count(audit, "collaboration_account_without_identity")
            continue
        removed = _obj(account.get("removedMessages"))
        conversations = {}
        for reply_key, reply in sorted(messages.items()):
            reply = _obj(reply)
            sender = _obj(reply.get("sender"))
            role = _text(sender.get("type"))
            if role not in _AGENT or not _text(sender.get("id")):
                continue
            cid = _text(reply.get("conversationId"))
            rid = _text(reply.get("messageId"))
            pid = _text(reply.get("replyToMessageId"))
            card_id = _text(_obj(reply.get("cardRef")).get("cardId"))
            if not cid or rid != reply_key or not pid or not card_id:
                count(audit, "collaboration_unlinked_replies")
                continue
            if _denied(account, cid) or rid in removed or pid in removed:
                count(audit, "collaboration_removed_or_revoked")
                continue
            prompt = _obj(messages.get(pid))
            actor = _obj(prompt.get("sender"))
            if (prompt.get("conversationId") != cid or prompt.get("messageId") != pid
                    or _text(actor.get("type")) not in _HUMAN or actor.get("id") != user_id):
                count(audit, "collaboration_unowned_or_unlinked_prompts")
                continue
            card = _obj(cards.get(card_id))
            link = _obj(card.get("messageLink"))
            if (card.get("cardId") != card_id or card.get("resourceState") != "AVAILABLE"
                    or card.get("contentStatus") not in ("FINAL", "CARD_CONTENT_STATUS_FINAL")
                    or card.get("partial") or card.get("contentUnsupported")
                    or link.get("cid") not in (None, "", cid) or link.get("messageId") not in (None, "", rid)):
                count(audit, "collaboration_unavailable_cards")
                continue
            answer = _card_text(card)
            question = _text(prompt.get("text"))
            if answer is None or not question:
                count(audit, "collaboration_incomplete_or_blocked_cards")
                continue
            turns = conversations.setdefault(cid, {})
            if pid not in turns:
                t = make_turn(_stamp(prompt.get("createdAt")), question)
                t["user_message_id"] = pid
                turns[pid] = t
            turn = turns[pid]
            add_text(turn, answer[0])
            if answer[1]:
                related = turn.setdefault("collaboration_acp_session_ids", [])
                if answer[1] not in related:
                    related.append(answer[1])
            end = _stamp(card.get("terminalAt")) or _stamp(card.get("updatedAt"))
            observed_until(turn, end)
        for cid, by_prompt in sorted(conversations.items()):
            # Scope a conversation to its workspace and account; never emit personal
            # user and organization identifiers in place of a public session ID.
            key = json.dumps([account_id, user_id, account.get("orgId"), cid], ensure_ascii=False, separators=(",", ":"))
            sid = "collaboration-" + hashlib.sha256(key.encode()).hexdigest()
            turns = sorted(by_prompt.values(), key=lambda t: (t["timestamp"] or "", t["user_message_id"]))
            no_end = {id(t) for t in turns if not t.get("ended_at")}
            meta = dict(client="qwen_work", session_id=sid, source_path=str(path), workspace_path=None,
                        source_format="qwen_work_collaboration_v1", tools_observed=False)
            for group in grouped_sessions(meta, turns, audit):
                for turn in group["turns"]:
                    if id(turn) in no_end:
                        turn["duration_sec"] = None
                yield group
