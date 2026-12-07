import json
import gzip
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from parsers import claude_chat
from parsers._webcache import HEADER,EOF


ORG="00000000-0000-0000-0000-000000000001"
SID="00000000-0000-0000-0000-000000000002"


def cache(path,url,obj,bad=False):
    key=b"1/0/ "+url.encode();body=gzip.compress(json.dumps(obj).encode(),mtime=0)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(struct.pack("<QIIII",HEADER,5,len(key),0,0)+key+body+
        struct.pack("<QIIII",EOF,1,0 if bad else zlib.crc32(body),0,0)+
        struct.pack("<QIIII",EOF,0,0,0,0))


def msg(id,role,sec,text,parent=None,**kw):
    return dict(uuid=id,sender=role,created_at=f"2026-04-01T00:00:0{sec}Z",text=text,parent_message_uuid=parent,**kw)


class ClaudeChat(unittest.TestCase):
    def test_crc_cache_endpoint_and_branch_owners(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/"Library/Application Support/Claude/Cache/Cache_Data"
            url=f"https://claude.ai/api/organizations/{ORG}/chat_conversations/{SID}?tree=True"
            u=msg("u","human",1,"first")
            v=msg("v","human",2,"second")
            a=msg("a","assistant",3,"reply to first","u",content=[
                dict(type="tool_use",name="read",id="tool",input={"path":"/w/a.md"}),
                dict(type="tool_result",tool_use_id="tool",is_error=False)])
            cache(folder/"1_0",url,dict(uuid=SID,chat_messages=[u,v]))
            cache(folder/"2_0",url,dict(uuid=SID,chat_messages=[u,a]))
            cache(folder/"3_0",url,dict(uuid=SID,chat_messages=[]),bad=True)
            cache(folder/"4_0",f"https://invalid.example/?link={url}",dict(uuid=SID,chat_messages=[msg("z","human",1,"other")]))
            audit={}
            s,=claude_chat.parse(root,audit)
            self.assertEqual([t["user_text"] for t in s['turns']],["first","second"])
            t=s["turns"][0];self.assertEqual(t["assistant_text"],"reply to first")
            self.assertEqual(t["steps"][0]["outcome"],"success")
            self.assertFalse(t["usage"]["is_observed"])
            self.assertEqual(audit["mirror_message_rows"],1)
            self.assertEqual(len(audit["claimed_paths"]),3)
            self.assertEqual(audit["unreadable_response_ValueError"],1)

    def test_cached_paginated_chatgpt_with_index_only_and_room_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            d=home/"Library/Caches/MacApp/Default/Cache/Cache_Data"
            base="https://chatgpt.com/backend-api/"
            user=dict(id="u",author={"role":"user"},create_time=1770000000,
                      metadata={"turn_exchange_id":"exchange"},content={"parts":["human text"],"content_type":"text"})
            reply=dict(id="a",author={"role":"assistant"},create_time=1770000002,
                       metadata={"parent_id":"u","turn_exchange_id":"exchange"},content={"parts":["done"],"content_type":"text"})
            cache(d/"1_0",base+"conversations/"+SID,{"conversation_id":SID,"messages":[user]})
            cache(d/"2_0",base+"conversations/"+SID+"/messages",{"messages":[user,reply]})
            cache(d/"3_0",base+"conversations",{"items":[{"id":SID},{"id":"index-only"}]})
            cache(d/"4_0",base+"messaging/rooms/"+SID+"/messages",{"items":[{"role":"user","id":"uncertain","content":{"text":"room"}}]})
            a={}; s,=claude_chat.parse(home,a)
            t,=s['turns']
            self.assertEqual((s['client'],t['user_text'],t['assistant_text']),("chatgpt","human text","done"))
            self.assertEqual((a['chatgpt_index_ids_without_cached_body'],a['chatgpt_room_messages_without_confirmed_agent_reply']),(1,1))

    def test_room_agent_trigger_requires_personal_attribution_to_join_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            h=Path(tmp)
            p=h/"Library/Caches/Sample/Default/Cache/Cache_Data/room_0"
            def message(id, trigger, author):
                return dict(role="user",id=id,account_user_id=author,created_at="2026-06-01T00:00:00Z",
                            content={"text":id},message_metadata={"turn_trigger":trigger})
            items=[message("h1","chatgpt_messaging","a"),message("h2","chatgpt_messaging","b"),
                   message("system","clock","a"),message("room-message",None,"a")]
            cache(p,"https://chatgpt.com/backend-api/messaging/rooms/room-AbC/messages",{"items":items})
            a={};s=list(claude_chat.parse(h,a))
            self.assertEqual(len(s),2)
            self.assertTrue(all(v["ownership_status"]=="unverified" for v in s))
            self.assertEqual({v["turns"][0]["user_message_id"] for v in s},{"h1","h2"})
            self.assertEqual(a["shared_room_agent_directed_human_inputs"],2)

    def test_export_single_human_and_no_reply(self):
        audit={};s,=claude_chat.export_sessions([dict(uuid=SID,chat_messages=[msg("a","human",1,"hi")])],Path("conversations.json"),audit)
        self.assertEqual((s["session_id"],s["turns"][0]["user_text"]),(SID,"hi"))
