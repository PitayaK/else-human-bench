import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from metrics.run_steps import run_statistics
from parsers import _opencode, openclaw
from pipeline.context import branch_context
from tests.test_l1 import cleaned


START = 1767225600000


def relational(replies, users=(("input",0),)):
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript("""
            create table session(id, time_created, parent_id, directory);
            create table message(id, session_id, time_created, data);
            create table part(id, message_id, session_id, data);
            insert into session values ('s', 1767225600000, null, '/workspace');
        """)
        for uid, at in users:
            db.execute("insert into message values (?,'s',?,?)",(uid,START+at,json.dumps({"role":"user"})))
            db.execute("insert into part values (?,?,'s',?)",(uid+"-body",uid,json.dumps({"type":"text","text":"request"})))
        for mid,parent,start,stop,reason,call,finished in replies:
            data={"role":"assistant","parentID":parent,"time":{"created":START+start,"completed":START+stop},"finish":reason}
            db.execute("insert into message values (?,'s',?,?)",(mid,START+start,json.dumps(data)))
            parts=[{"type":"step-start"}]
            if call:
                parts.append({"type":"tool","tool":"read","callID":call,"state":{"status":"completed","output":"ok"}})
            if finished:
                parts.append({"type":"step-finish","reason":reason})
            for i,part in enumerate(parts):
                db.execute("insert into part values (?,?,'s',?)",(mid+str(i),mid,json.dumps(part)))
        result, = _opencode.sessions(db,Path("store.db"),{})
        return result


def row(mid, parent, role, finish=None, calls=(), result=None, **extra):
    message={"role":role}
    if role=='user': message['content']='input'
    elif role=='assistant':
        message['content']=[{"type":"toolCall","id":c,"name":"read"} for c in calls]
        message['stopReason']=finish
    else:
        message.update(toolCallId=result,content="done",isError=False)
    return dict(id=mid,parentId=parent,type="message",message=message,**extra)


def journal(entries):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"s.jsonl"
        with p.open("w") as f:
            f.write(json.dumps({"type":"session","id":"s","version":3,"timestamp":"2026-01-01T00:00:00Z"})+"\n")
            for i,r in enumerate(entries):
                f.write(json.dumps({"timestamp":START+i,**r})+"\n")
        s,=openclaw._read(p,{},label="qclaw")
        return s


class OpenAgentRunEdges(unittest.TestCase):
    def test_opencode_group_is_one_native_prompt_loop_across_model_calls(self):
        s=relational([("a","input",1,3,"tool-calls","c",True),("b","input",3,4,"tool-calls","d",True),
                      ("z","input",5,6,"stop",None,True)])
        self.assertEqual(run_statistics([s])["total"]["observed_steps"],2)
        t,=s["turns"]
        self.assertEqual(t["run_boundary"]["terminal_id"],"z")
        self.assertEqual(t["steps"][1]["run_boundary"]["assistant_id"],"b")
        self.assertEqual(t["steps"][0]["source_locator"]["id"],"a1")

    def test_opencode_requires_one_lifecycle_and_unambiguous_input(self):
        rows=[("a","input",1,3,"tool-calls","c",True),("z","input",4,6,"stop",None,True)]
        for source in [relational(rows[:-1]),relational([rows[0],(*rows[1][:-1],False)]),
                       relational(rows+[("zz","input",7,8,"stop",None,True)]),
                       relational(rows,users=(("input",0),("steer",2)))]:
            self.assertEqual(run_statistics([source])["total"]["runs"],0)

    def test_opencode_conflicting_part_call_ids_are_quarantined(self):
        s=relational([("a","input",1,2,"tool-calls","c",True),("b","input",2,3,"tool-calls","c",True),
                      ("c","input",3,4,"tool-calls","separate",True),("z","input",4,5,"stop",None,True)])
        result=run_statistics([s])
        self.assertEqual(result["total"]["observed_steps"],1)
        self.assertEqual(result["coverage"]["overall"]["steps_with_conflicting_run_evidence"],1)

    def test_pi_chain_supports_multiple_tool_results_and_resets(self):
        s=journal([row("u",None,"user"),row("a","u","assistant","toolUse",("c","d")),
                   row("x","a","toolResult",result="d"),row("y","x","toolResult",result="c"),
                   row("z","y","assistant","stop"),row("u2","z","user"),
                   row("a2","u2","assistant","aborted")])
        r=run_statistics([s])
        self.assertEqual(r["total"]["observed_steps"],2)
        self.assertEqual(r["coverage"]["overall"]["human_runs"],2)
        self.assertEqual(s["turns"][0]["steps"][0]["result_locator"]["id"],"y")

    def test_pi_branches_interruptions_dangling_receipts_and_missing_parents(self):
        seq=[row("u",None,"user"),row("a","u","assistant","toolUse",("c",)),
             row("r","a","toolResult",result="c"),row("z","r","assistant","stop")]
        cases=[seq[:-1], seq+[row("again","u","assistant","stop")],
               [seq[0],seq[1],row("u2","a","user"),row("z","u2","assistant","stop")],
               [seq[0],seq[1],row("r","a","toolResult",result="wrong"),seq[-1]],
               [seq[0],seq[1],row("r","missing","toolResult",result="c"),seq[-1]]]
        for entries in cases:
            with self.subTest(entries=len(entries)):
                self.assertEqual(run_statistics([journal(entries)])["total"]["runs"],0)

    def test_pi_two_independent_followups_each_keep_its_native_path(self):
        s=journal([row("root",None,"user"),row("draft","root","assistant","stop"),
                   row("one","draft","user"),row("two","draft","user"),
                   row("a","one","assistant","toolUse",("c",)),row("b","two","assistant","toolUse",("d",)),
                   row("ra","a","toolResult",result="c"),row("rb","b","toolResult",result="d"),
                   row("za","ra","assistant","stop"),row("zb","rb","assistant","stop")])
        self.assertEqual([(t['user_message_id'],[x['call_id'] for x in t['steps']]) for t in s['turns']],
                         [('root',[]),('one',['c']),('two',['d'])])
        total=run_statistics([s])['total']
        self.assertEqual(total['runs'],3)
        self.assertEqual(total['confirmed_zero']['runs'],1)

    def test_fake_qclaw_ui_does_not_mask_later_real_submission(self):
        s=journal([row("demo",None,"user",isFake=True,fakeData={"featureKey":"skill"}),
                   row("preview","demo","assistant","stop",isFake=True,fakeData={"featureKey":"skill"}),
                   row("u","preview","user"),row("a","u","assistant","toolUse",("c",)),
                   row("r","a","toolResult",result="c"),row("z","r","assistant","stop")])
        self.assertEqual([t['user_message_id'] for t in s['turns']],['u'])
        self.assertEqual(len(s['control_events']),2)
        self.assertEqual(run_statistics([s])["total"]["runs"],1)

    def test_pi_branch_context_uses_native_parent_through_metadata_and_tool_receipts(self):
        a,b=row("A","ra","assistant","stop"),row("B","rb","assistant","stop")
        a["message"]["content"]=[{"type":"text","text":"draft A"}]
        b["message"]["content"]=[{"type":"text","text":"draft B"}]
        s=journal([row("root",None,"user"),row("ca","root","assistant","toolUse",("call-a",)),
                   row("ra","ca","toolResult",result="call-a"),a,
                   row("cb","root","assistant","toolUse",("call-b",)),
                   row("rb","cb","toolResult",result="call-b"),b,
                   {"id":"meta","parentId":"A","type":"thinking_level_change"},
                   row("follow","meta","user"),row("unknown","missing","user")])
        sessions,_=cleaned(s)
        first,follow,unknown=sessions[0]["turns"]
        self.assertEqual((first["parent_status"],follow["parent_message_id"],unknown["parent_status"]),
                         ("root","A","unresolved"))
        view=branch_context(sessions,"qclaw","s",follow["event_id"])
        self.assertEqual([r["user_message_id"] for r in view],["root","follow"])
        self.assertEqual(view[0]["assistant_text"],"draft A")
        self.assertEqual([r["call_id"] for r in view[0]["steps"]],["call-a"])
        self.assertEqual([v["user_message_id"] for v in branch_context(sessions,"qclaw","s",unknown["event_id"])],
                         ["unknown"])

    def test_pi_assistant_with_dangling_parent_only_has_session_attribution(self):
        s=journal([row("u",None,"user"),row("orphan","not-in-log","assistant","toolUse",("c",)),
                   row("receipt","orphan","toolResult",result="c"),row("later","orphan","user")])
        self.assertEqual(s["turns"][0]["steps"],[])
        self.assertEqual(s["unassigned_steps"][0]["call_id"],"c")
        self.assertEqual(s["turns"][1]["parent_status"],"unresolved")
        self.assertEqual(run_statistics([s])['total']['runs'],0)
