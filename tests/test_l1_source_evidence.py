import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from parsers import claude_code, codex, desktop_sources, kimi_code
from parsers._exports import chatgpt_sessions
from parsers.common import finish_step, make_step
from parsers.registry import collect
from tests.test_claude_kimi import claude, put_rows
from tests.test_codex import event, write_trace


class SourceEvidence(unittest.TestCase):
    def test_claude_suggested_launch_is_not_an_automatic_child(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)/".claude/projects/test"
            call=dict(type="tool_use",id="offer",name="client_spawn_task",input={"prompt":"run the offered task"})
            response="A chip is showing for the user — they can start it with one click, or dismiss it."
            put_rows(base/"parent.jsonl",[claude("user",1,"prepare a follow-up"),
                claude("assistant",2,[call]),claude("user",3,[dict(type="tool_result",tool_use_id="offer",
                content=[{"type":"text","text":response}])])])
            put_rows(base/"child.jsonl",[claude("user",4,"run the offered task")])
            actual={s["session_id"]:s for s in claude_code.parse(Path(directory),{})}
            self.assertEqual(set(actual),{"parent","child"})
            self.assertNotIn("delegated_executions",actual["parent"]["turns"][0])
            self.assertIs(actual["parent"]["turns"][0]["steps"][0]["human_start_offer"], True)

    def test_kimi_permission_wait_and_server_submit_event(self):
        from tests.test_kimi_alternate import payload,write,TS
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)
            server=home/".kimi-code/server/events/session_x.jsonl"
            write(server,[{"kind":"journal_header","version":1,"epoch":"epoch1","created_at":TS},
                payload(1,"prompt.submitted",promptId="prompt",createdAt=TS),
                payload(2,"turn.started",prompt="run",turnId=1,promptId="prompt",origin={"kind":"user"}),
                payload(3,"turn.step.started",turnId=1,stepId="step"),
                payload(4,"permission.approval.requested",turnId=1,id="request",toolCallId="call"),
                payload(5,"event.approval.requested",turn_id=1,approval_id="request",tool_call_id="call"),
                payload(6,"permission.approval.resolved",turnId=1,id="request",decision="approve"),
                payload(7,"event.approval.resolved",approval_id="request",decision="approve"),
                payload(8,"turn.step.completed",turnId=1,stepId="step"),
                payload(9,"turn.ended",turnId=1)])
            session,=kimi_code.parse(home,{})
            turn,=session["turns"]
            self.assertEqual(turn["submitted_at"],kimi_code.utc(TS))
            pause,=turn["pause_intervals"]
            self.assertEqual((pause["started_at"],pause["ended_at"]),(kimi_code.utc(TS+4),kimi_code.utc(TS+6)))
            step,=turn["execution_intervals"]
            self.assertEqual((step["started_at"],step["ended_at"]),(kimi_code.utc(TS+3),kimi_code.utc(TS+8)))
            self.assertEqual(step["source_locator"]["line"],9)
            self.assertEqual(turn["completed_at"],kimi_code.utc(TS+9))

    def test_ui_projection_consumes_once_per_native_submission_and_keeps_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)
            native = "turn"
            calls=[event(0,"turn_context",dict(turn_id=native))]
            for i, text in enumerate(("one","two"),1):
                calls.extend([event(i,"response_item",dict(type="message",role="user",id="wire"+str(i),content=[
                     dict(type="input_text",text=text),dict(type="input_image"),dict(type="input_text",text="<image marker>")])),
                     event(i,"event_msg",dict(type="item_completed",turn_id=native,item=dict(
                     type="UserMessage",id="ui"+str(i),content=[dict(type="text",text=text),dict(type="local_image")])) )])
            calls.append(event(4,"event_msg",dict(type="turn_aborted",turn_id=native,reason="interrupted")))
            write_trace(home,calls)
            session,=codex.parse(home,{})
            self.assertEqual([t["user_text"] for t in session["turns"]],["one","two"])
            self.assertEqual([t["projection_message_ids"] for t in session["turns"]],[["wire1"],["wire2"]])
            ctrl,=session["control_events"]
            self.assertEqual((ctrl["kind"],ctrl["actor"]),("turn_aborted","unknown"))

    def test_rendered_single_block_matches_original_wire_blocks_only_within_transaction(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)
            calls=[]
            for index,native in enumerate(("first","independent-repeat"),1):
                calls.extend([event(index,"turn_context",dict(turn_id=native)),
                    event(index,"response_item",dict(type="message",role="user",id="wire"+native,
                        content=[dict(type="input_text",text="A\n\n"),dict(type="input_text",text="B"),
                                 dict(type="input_image")])),
                    event(index,"event_msg",dict(type="item_completed",turn_id=native,
                        item=dict(type="UserMessage",id="native"+native,content=[
                            dict(type="text",text="A\n\nB"),dict(type="image")])) )])
            write_trace(home,calls)
            session,=codex.parse(home,{})
            self.assertEqual([t["user_text"] for t in session["turns"]],["A\n\nB","A\n\nB"])
            self.assertEqual([t["projection_message_ids"] for t in session["turns"]],
                             [["wirefirst"],["wireindependent-repeat"]])

    def test_legacy_kimi_binds_numbered_step_to_prompt_and_merges_transport_once(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)
            now=1780272000
            main=home/".kimi-code/sessions/w/session-A/agents/main/wire.jsonl"
            def inner(sec,kind,**v):
                return dict(type="context.append_loop_event",time=now+sec,
                            event=dict(type=kind,turnId="0",step=1,**v))
            put_rows(main,[dict(type="turn.prompt",time=now,input="Look",origin={"kind":"user"}),
                 inner(1,"step.begin",uuid="native-step"),
                 inner(2,"content.part",stepUuid="native-step",part={"type":"text","text":"answer"}),
                 inner(3,"step.end",uuid="end"),dict(type="turn.ended",time=now+4,turnId=0)])
            session = kimi_code._parse_wire(main.parents[2],main,{})
            t,=session["turns"]
            self.assertEqual((t["native_turn_id"], t["assistant_text"]),("0","answer"))
            span,=t["execution_intervals"]
            self.assertEqual(span["ended_at"],kimi_code.utc(now+3))
            candidate = dict(turns=[dict(t,user_message_id="transport-prompt")])
            kimi_code._merge_server(session,candidate,{})
            self.assertEqual(len(session["turns"]),1)
            self.assertEqual(len(t["execution_intervals"]),1)

    def test_async_codex_call_reply_and_usage_follow_native_turn(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            def item(second, native, typ, mid, **fields):
                return event(second, "event_msg", dict(type="item_completed",turn_id=native,
                             item=dict(type=typ,id=mid,**fields)))
            full = "长内容" * 2000 + "尾部"
            counts = dict(input_tokens=3,cached_input_tokens=0,output_tokens=2,total_tokens=5)
            write_trace(home, [
                item(1,"A","userMessage","human-A",content="核对数字"),
                item(2,"B","userMessage","human-B",content="修改标题"),
                item(3,"A","commandExecution","check",command="cat file.txt",aggregatedOutput=full,
                     exitCode=0,status="completed"),
                item(4,"A","agentMessage","reply",text=full,phase="final_answer"),
                event(5,"token_usage_record",dict(turn_id="A",thread_token_usage=counts,usage=counts)),
                item(6,"absent","commandExecution","extra",command="pwd",status="completed"),
            ])
            session, = codex.parse(home,{})
            first, second = session["turns"]
            self.assertEqual(first["assistant_text"],full)
            self.assertEqual(first["messages"][0]["id"],"reply")
            self.assertEqual(first["steps"][0]["result"]["aggregatedOutput"],full)
            self.assertFalse(first["steps"][0]["start_observed"])
            self.assertEqual(first["usage"]["total_tokens"],5)
            self.assertEqual((second["assistant_text"],second["steps"]),("",[]))
            self.assertEqual(session["unassigned_steps"][0]["call_id"],"extra")
            self.assertTrue(first["completed_at"])
            self.assertTrue(Path(first["source_locator"]["path"]).exists())

    def test_native_question_and_annotation_preserve_authors_and_references(self):
        envelope = "<send_user_message_question_reply>" + json.dumps([
            dict(questionItemId="q",question="Which option?",answer="second")]) + "</send_user_message_question_reply>"
        question = codex._user(dict(content=envelope),True)
        self.assertEqual(question["text"],"second")
        self.assertEqual(question["answer_parts"][0]["question"],"Which option?")
        annotated = ('# Response annotations:\n<response-annotations>' + json.dumps([
            dict(id="note",text="the prior assistant text",annotation="change this",source={"messageId":"m"})])
            + '</response-annotations>\n\n## My request:\ncontinue')
        result = codex._user(dict(content=annotated),True)
        self.assertEqual(result["text"],"change this\ncontinue")
        self.assertEqual(result["answer_parts"][0]["target"],{"messageId":"m"})
        self.assertEqual(result["answer_parts"][0]["quoted_text"],"the prior assistant text")
        self.assertEqual(codex._user(dict(content="quoted example: " + envelope),True)["text"],"quoted example: " + envelope)

    def test_claude_questions_and_sibling_lineage(self):
        tool = dict(type="tool_use",id="ask",name="AskUserQuestion",input={
            "questions":[dict(question="Which?",options=[{"label":"two"}])]})
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            logfile = home/".claude/projects/work/session.jsonl"
            put_rows(logfile,[
                claude("user",1,"task",uuid="root",parentUuid=None),
                claude("assistant",2,[tool],uuid="a",parentUuid="root"),
                claude("user",3,[dict(type="tool_result",tool_use_id="ask",content="reply")],
                       uuid="answer",parentUuid="a",toolUseResult={"answers":{"Which?":"two"}}),
                claude("assistant",4,"first direction",uuid="reply1",parentUuid="answer"),
                claude("assistant",5,"another branch",uuid="reply2",parentUuid="root"),
                claude("user",6,"continue first direction",uuid="follow",parentUuid="reply1"),
            ])
            session, = claude_code.parse(home,{})
            root,answer,follow=session["turns"]
            self.assertEqual(root["assistant_text"],"another branch")
            self.assertEqual(follow["parent_message_id"],"reply1")
            self.assertEqual(answer["answer_parts"][0]["question"],"Which?")
            self.assertEqual(answer["answer_parts"][0]["answer"],"two")
            self.assertEqual(answer["answer_parts"][0]["options"],[{"label":"two"}])
            self.assertEqual(answer["parent_message_id"],"a")
            self.assertEqual(root["steps"][0]["result"],"reply")

    def test_hidden_chatgpt_prompt_does_not_append_reply_to_human(self):
        mapping={}
        for pos,(mid,parent,role,hidden) in enumerate([
            ("human",None,"user",False), ("reply","human","assistant",False),
            ("injected","reply","user",True), ("hidden-reply","injected","assistant",False),
            ("sibling","human","assistant",False), ("follow","reply","user",False),
        ]):
            mapping[mid]=dict(parent=parent,message=dict(id=mid,role=role,create_time=1767225600+pos,
                content=mid,metadata={"is_visually_hidden_from_conversation":hidden}))
        session,=chatgpt_sessions(dict(id="s",mapping=mapping),Path("export"),{})
        first,follow=session["turns"]
        self.assertEqual({m["id"] for m in first["messages"]},{"reply","sibling"})
        self.assertEqual(follow["parent_message_id"],"reply")
        self.assertNotIn("hidden-reply",first["assistant_text"])

    def test_dated_and_undated_desktop_rows_are_separated(self):
        rows=[dict(sid="s",mid=i,role=role,body=body,ts=ts,workspace=None,title=None)
              for i,(role,body,ts) in enumerate([("user","undated",None),
              ("assistant","reply",1767225600),("user","dated",1767225601)])]
        dated,undated=desktop_sources._sql_sessions(rows,"demo",Path("db"),{})
        self.assertEqual([t["user_text"] for t in dated["turns"]],["dated"])
        self.assertEqual(undated["turns"][0]["assistant_text"],"reply")
        self.assertIsNone(undated["turns"][0]["timestamp"])

    def test_generic_example_in_zip_requires_the_same_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory)/"home"
            p=home/"Downloads"/"example.zip"
            p.parent.mkdir(parents=True)
            with zipfile.ZipFile(p,"w") as archive:
                archive.writestr("samples/conversations.json",json.dumps({"messages":[
                    {"role":"user","content":"example","timestamp":1767225600}]}))
            records,_=collect(home,[],Path(directory)/"outside")
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]["ownership_status"],"unverified")

    def test_receipt_text_and_arguments_round_trip_without_image_or_thought_bytes(self):
        command = "echo " + "x"*2500
        step=make_step("exec_command",{"cmd":command},None,None)
        result=[dict(type="text",text="完整"*2000+"末尾"),
                dict(type="image",source={"type":"base64","data":"not-a-pixel"}),
                dict(type="redacted_thinking",data="hidden content")]
        finish_step(step,result,False)
        self.assertEqual(step["command"],command)
        self.assertEqual(step["arguments"],{"cmd":command})
        self.assertEqual(step["result"][0]["text"],result[0]["text"])
        self.assertNotIn("not-a-pixel",json.dumps(step))
        self.assertNotIn("hidden content",json.dumps(step))
