import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from parsers import desktop_sources as desktop
from parsers import _browser_chats
from parsers._indexeddb import checksum, unsnappy


def vi(n):
    result = bytearray()
    while n >= 128:
        result.append(128 | n&127)
        n >>= 7
    return bytes(result)+bytes([n])


def text(b):
    return vi(len(b))+b


def v8(v):
    if isinstance(v,dict):
        return b"o"+b"".join(v8(k)+v8(x) for k,x in v.items())+b"{"+vi(len(v))
    if isinstance(v,str):
        return b"S"+text(v.encode())
    if isinstance(v,int):
        return b"N"+struct.pack("<d",v)
    raise TypeError()


def journal(data):
    return struct.pack("<IHB",checksum(b"\1"+data),len(data),1)+data


def fake_store(folder, events):
    folder.mkdir(parents=True)
    (folder/"CURRENT").write_text("MANIFEST-000001\n")
    (folder/"MANIFEST-000001").write_bytes(journal(b"\x02\x03"))
    entries = [(True,b"\0\1\0\0\x32\x02\0","events".encode("utf-16be"))]
    for key,obj in events:
        entries.append((bool(obj),b"\0\1\2\1"+key.encode(),b"\1\xff\x15\xfe"+b"\0"*12+b"\xff\x10"+v8(obj) if obj else b""))
    body = struct.pack("<QI",1,len(entries)) + b"".join(bytes([tag])+text(k)+(text(v) if tag else b"") for tag,k,v in entries)
    (folder/"000003.log").write_bytes(journal(body))


def event(eid, kind="chat", sender="user", ts=1780000000000, **extra):
    return dict(sessionId="native", payload=dict(id=eid,type=kind,sender=sender,timestamp=ts,**extra))


class DesktopSources(unittest.TestCase):
    def test_indexed_wal_revisions_tombstones_and_mirrors(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Path(tmp)
            a,b=h/"app_manus_0.indexeddb.leveldb", h/"cue_desktop_0.indexeddb.leveldb"
            u=event("u",content="hello")
            fb=event("answer",sender="assistant",ts=1780000001000,content="done")
            fake_store(a,[("u",u),("deleted",event("deleted",content="removed")),("deleted",None),("reply",fb)])
            fake_store(b,[("u",u),("reply",fb),("t",event("t","toolUsed",ts=1780000000500,actionId="k",
                        tool="text_editor",status="success",detail={"textEditor":{"action":"read","path":"/work/README.md"}}))])
            # An abandoned log older than the manifest is not part of current state.
            (a/"000002.log").write_bytes(b"not a database journal")
            audit={}
            (s,)=desktop.parse_indexed([a,b],audit)
            self.assertEqual(len(s["turns"]),1)
            self.assertEqual(s["turns"][0]["assistant_text"],"")
            self.assertEqual(s["unassigned_messages"][0]["text"],"done")
            self.assertEqual(s["unassigned_steps"][0]["read_paths"],["/work/README.md"])
            self.assertEqual(audit["shared_native_events_removed"],2)
            self.assertEqual(s["client"],"cue")

    def test_unreadable_event_cache_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"weird.indexeddb.leveldb"
            fake_store(root,[("u",event("u",content="hi"))])
            wal=root/"000003.log"
            data=wal.read_bytes()
            wal.write_bytes(data[:-1]+bytes([data[-1]^1]))
            audit={}
            self.assertEqual(list(desktop.parse_indexed(root,audit)),[])
            self.assertEqual(audit["indexeddb"][str(root)]["status"],"unreadable_or_unsupported")

    def test_snappy_overlapping_copy(self):
        # One literal 'a', then a 5-byte copy from offset one.
        self.assertEqual(unsnappy(bytes([6,0,97,5,1])),b"aaaaaa")
        with self.assertRaises(ValueError):
            unsnappy(bytes([8,5,1]))

    def test_cindy_reads_current_wal_and_ignores_schedule(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Path(tmp);root=h/"Library/Application Support/Cindy";root.mkdir(parents=True)
            f=root/"cindy-test.db"
            db=sqlite3.connect(f)
            try:
                db.execute("pragma journal_mode=wal")
                db.executescript("create table sessions(id,title,working_dir);create table messages(id,session_id,content,role,created_at);create table schedule_runs(session_id);")
                db.executemany("insert into sessions values(?,?,?)",[("one","one","/work"),("bot","scheduled","/")])
                db.executemany("insert into messages values(?,?,?,?,?)",[(1,"one","hello","user",1780000000),(2,"bot","scheduled","user",1780000000)])
                db.execute("insert into schedule_runs values('bot')")
                db.commit()
                monitor=Path(str(f)+"-wal");unchanged=monitor.read_bytes()
                (s,)=desktop.parse(h,{})
                self.assertEqual(s["session_id"],"one")
                self.assertEqual(s["turns"][0]["user_text"],"hello")
                self.assertEqual(unchanged,monitor.read_bytes())
            finally:
                db.close()

    def test_browser_message_cache_reconciles_local_echoes_and_rejects_empty_placeholders(self):
        remote = dict(conversation_id="room", message_id="server", local_message_id="local", create_time=1780000000000,
                      content_obj={"text":"hello"}, user_type=1)
        answer = dict(conversation_id="room", message_id="reply", create_time=1780000001000, content_obj={"text":"done"},user_type=2)
        local = dict(local_conversation_id="draftRoom", local_message_id="local", conversation_id="room",
                     content_obj={"text":"hello"}, user_type=1, local={"status":"SentInLocalConversation"})
        new = dict(local,local_message_id="new",create_time=1780000002000,content_obj={"text":"next"})
        mock = dict(local,local_message_id="mock",user_type=2)
        audit = {}
        values = [("store",{"state":{"messageMap":{"room":{"a":remote,"b":answer}},
                                       "localMessageMap":{"room":{"a":local,"b":new,"c":mock}}}})]
        s, = list(_browser_chats._doubao(values,Path("/profile"),audit))
        self.assertEqual(audit["local_echo_rows_removed"],1)
        self.assertEqual([t["user_text"] for t in s["turns"]],["hello","next"])
        self.assertEqual(s["turns"][0]["assistant_text"],"done")

    def test_public_perplexity_query_result_never_establishes_personal_authorship(self):
        r = dict(backend_uuid="question",query_str="user's question",prompt_source="user",
                 entry_created_datetime="2026-04-05T06:07:08+00:00", access_level="PUBLIC_READ",
                 text=json.dumps([dict(step_type="FINAL",content={"answer":"answer"})]))
        s, = list(_browser_chats._perplexity([("keyval",[r,r])],Path("/cache"),{}))
        self.assertEqual(s["ownership_status"],"unverified")
        self.assertEqual(len(s["turns"]),1)
        self.assertEqual(s["turns"][0]["assistant_text"],"answer")

    def test_untimed_native_event_is_retained_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"cue_desktop_0.indexeddb.leveldb"
            fake_store(folder,[("a",event("a",content="dated")),
                               ("b",event("b",ts="missing",content="undated"))])
            rows=list(desktop.parse_indexed(folder,{}))
            self.assertEqual([s["time_status"] for s in rows],["dated","undated"])
            self.assertIsNone(rows[1]["turns"][0]["timestamp"])

    def test_vscode_explicit_legacy_session_preserves_text_and_unknown_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Path(tmp);root=h/".config/Code/User/workspaceStorage/p/chatSessions";root.mkdir(parents=True)
            (root/"session.json").write_text(json.dumps({"sessionId":"sid","requests":[{"message":{"text":"hi"},"response":[{"value":"done"}]}]}))
            (s,)=desktop.parse(h,{})
            self.assertEqual(s["time_status"],"undated")
            self.assertEqual(s["turns"][0]["assistant_text"],"done")
