import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parsers import codex


def event(second, record, payload):
    return dict(timestamp=f'2026-01-01T00:00:{second:02d}Z', type=record, payload=payload)


def message(text, role='user'):
    return dict(type='message', role=role, content=[dict(type='input_text', text=text)])


def write_trace(root, events, sid='abc', extra=None, compressed=False):
    path = root/'.codex/sessions'/f'{sid}.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [event(0, 'session_meta', dict(id=sid, source='vscode', cwd='/project', **(extra or {}))), *events]
    data = ('\n'.join(map(json.dumps, rows))+'\n').encode()
    if compressed:
        path = path.with_suffix('.jsonl.zst')
        data = codex.zstd.compress(data)
    path.write_bytes(data)


class CodexTests(unittest.TestCase):
    def test_conflicting_call_id_and_orphan_receipt_do_not_become_exact_zero_runs(self):
        from metrics.run_steps import run_statistics
        events = []
        for i, (run, cid) in enumerate((("r1","shared"),("r2","shared"),("r3","independent"),("r4",None))):
            start = i*5
            call = ({"type":"function_call","name":"lookup","call_id":cid} if cid else
                    {"type":"function_call_output","call_id":"missing","output":"result"})
            events.extend([event(start,"event_msg",{"type":"task_started","turn_id":run}),
                           event(start+1,"response_item",dict(message("work"),id="user-"+run)),
                           event(start+2,"response_item",call),
                           event(start+3,"event_msg",{"type":"task_complete","turn_id":run})])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_trace(root,events)
            session,=codex.parse(root,{})
            self.assertEqual([t["run_tool_history_status"] for t in session["turns"]],
                             ["partial","partial","complete","partial"])
            self.assertEqual([len(t["steps"]) for t in session["turns"]],[0,0,1,0])
            conflict,=session["unassigned_steps"]
            self.assertTrue(conflict["run_boundary_conflict"])
            self.assertEqual(conflict["candidate_native_turn_ids"],["r1","r2"])
            self.assertNotIn("native_turn_id",conflict)
            result=run_statistics([session])
            self.assertEqual(result["total"]["runs"],1)
            self.assertEqual(result["total"]["observed_steps"],1)
            self.assertEqual([r["step_count_status"] for r in result["runs"]],
                             ["unknown","unknown","exact","unknown"])
            self.assertEqual(result["coverage"]["overall"]["steps_with_conflicting_run_evidence"],1)

    def test_run_history_can_be_complete_when_steering_obscures_each_input(self):
        opening = event(0,"event_msg",{"type":"task_started","turn_id":"r"})
        closing = event(6,"event_msg",{"type":"task_complete","turn_id":"r"})
        body = [event(1,"turn_context",{"turn_id":"r"}),
                event(2,"response_item",dict(message("Start"),id="one")),
                event(3,"response_item",dict(message("Also check this"),id="two")),
                event(4,"response_item",{"type":"function_call","name":"lookup","call_id":"one-tool"})]
        conflict = [event(5,"turn_context",{"turn_id":"other"}),
                    event(5,"response_item",{"type":"function_call","name":"lookup","call_id":"one-tool"})]
        for group, claimed in (([opening,*body,closing], True), ([*body,closing], False),
                               ([opening,*body], False), ([opening,*body,*conflict,closing],False)):
            with self.subTest(claimed=claimed), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_trace(root, group)
                session, = codex.parse(root,{})
                self.assertEqual([t.get("run_tool_history_status")=="complete" for t in session["turns"]],[claimed]*2)
                self.assertEqual([t["tool_history_status"] for t in session["turns"]],["partial"]*2)
                self.assertEqual(len(session["unassigned_steps"]),1)

    def test_indented_native_envelopes_keep_human_text_and_original_plain_text(self):
        annotations = "# Response annotations:\n<response-annotations>"+json.dumps([
            {"text":"quoted assistant","annotation":"human comment","id":"1"},
        ])+"</response-annotations>\n\n## My request:\n    keep my indentation"
        question = "<send_user_message_question_reply>"+json.dumps([
            {"question":"machine question","answer":"human answer"},
        ])+"</send_user_message_question_reply>"
        plain = "    a genuine indented code sample\n\tmore"
        malformed = "\n<send_user_message_question_reply>[broken]</send_user_message_question_reply>"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = ["\r\n\t"+annotations, "  \n"+question, plain, malformed]
            write_trace(root, [event(i,"response_item",message(t)) for i,t in enumerate(data,1)])
            s, = codex.parse(root,{})
            self.assertEqual([t["user_text"] for t in s["turns"]],
                             ["human comment\n    keep my indentation", "human answer", plain, malformed])
            self.assertEqual(s["turns"][0]["answer_parts"][0]["quoted_text"],"quoted assistant")
            self.assertEqual(s["turns"][1]["answer_parts"][0]["question"],"machine question")

    def test_native_and_wire_are_mirrors_and_cache_is_not_counted_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = dict(input_tokens=100, cached_input_tokens=90, output_tokens=6,
                          reasoning_output_tokens=3, total_tokens=106)
            write_trace(root, [
                event(0, 'event_msg', dict(type='task_started', turn_id='t')),
                event(1, 'response_item', message('# AGENTS.md instructions\n\n<INSTRUCTIONS>hidden</INSTRUCTIONS>')),
                event(1, 'response_item', message('Do the work')),
                event(1, 'event_msg', dict(type='item_completed', turn_id='t', item=dict(type='UserMessage',
                      id='u', content=[dict(type='text', text='Do the work'), dict(type='image')]))),
                event(2, 'turn_context', dict(turn_id='t', model='m')),
                event(2, 'response_item', dict(type='custom_tool_call', name='exec', input='read', call_id='wrapper')),
                event(3, 'event_msg', dict(type='item_completed', item=dict(type='CommandExecution', id='child',
                      command=['/bin/sh','-c','cat docs/a.md'], cwd='/project', exit_code=0, status='completed'))),
                event(4, 'response_item', dict(type='custom_tool_call_output', output='ok', call_id='wrapper')),
                event(4, 'response_item', dict(type='custom_tool_call', name='apply_patch', input='patch', call_id='patch')),
                event(4, 'event_msg', dict(type='item_completed', item=dict(type='FileChange', id='patch',
                      status='completed', changes={'docs/x.md':{'type':'add'}}))),
                event(4, 'response_item', dict(type='custom_tool_call_output', output='ok', call_id='patch')),
                event(5, 'token_usage_record', dict(thread_token_usage=record)),
                event(5, 'event_msg', dict(type='token_count', info={'total_token_usage':record})),
                event(6, 'response_item', message('Done', 'assistant')),
                event(6, 'event_msg', dict(type='item_completed', item=dict(type='AgentMessage', id='aa', text='Done'))),
            ])
            audit = {}
            (session,) = codex.parse(root, audit)
            (turn,) = session['turns']
            self.assertEqual(turn['user_text'], 'Do the work')
            self.assertEqual(turn['assistant_text'], 'Done')
            self.assertEqual(turn['image_count'], 1)
            self.assertEqual(turn['duration_sec'], 5)
            self.assertEqual(turn['model_name'], 'm')
            steps = turn['steps']
            self.assertEqual([s['tool_name'] for s in steps], ['exec_command','apply_patch'])
            self.assertEqual(steps[1]['write_paths'], ['/project/docs/x.md'])
            self.assertEqual(steps[0]['read_paths'], ['/project/docs/a.md'])
            self.assertEqual(turn['usage'], codex.usage(10,90,0,6))
            self.assertEqual(audit['counts']['human_candidates'], 1)

    def test_pending_tool_and_atomic_wire_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_trace(root, [
                event(1, 'response_item', message('Use it')),
                event(2, 'response_item', dict(type='function_call', name='exec_command',
                      arguments='{"cmd":"false"}', call_id='c')),
                event(3, 'response_item', dict(type='function_call_output', output='Process exited with code 1', call_id='c')),
                event(4, 'response_item', dict(type='function_call', name='exec_command',
                      arguments='{"cmd":"true"}', call_id='d')),
            ])
            steps = list(codex.parse(root, {}))[0]['turns'][0]['steps']
            self.assertEqual([s['outcome'] for s in steps], ['error','unknown'])

    def test_database_only_usage_and_machine_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = root/'.codex'
            store.mkdir()
            db = sqlite3.connect(store/'state_5.sqlite')
            db.execute('create table threads (id, source, thread_source, cwd, tokens_used)')
            db.executemany('insert into threads values (?,?,?,?,?)', [
                ('a','vscode','user','/project',100),('b','exec','user','/',20),
                ('c','{"subagent":{"other":"guardian"}}','user','/',30),
                ('d','vscode','automation','/',30),('e','vscode','user','/',5)])
            db.commit()
            db.close()
            db = sqlite3.connect(store/'thread_history_1.sqlite')
            db.execute('create table thread_items (thread_id, item_type, item_json, rollout_ordinal, created_at_ms)')
            it = dict(type='userMessage', id='u', content=[dict(type='text',text='Hello')])
            db.execute('insert into thread_items values (?,?,?,?,?)',('a','userMessage',json.dumps(it),1,1767225600000))
            db.commit()
            db.close()
            (store/'external_agent_session_imports.json').write_text(json.dumps(dict(records=[
                dict(source_path='/original/X.jsonl',imported_thread_id='a',imported_at=12345)])))
            connect = sqlite3.connect
            with patch.object(codex.sqlite3, 'connect', wraps=connect) as calls:
                audit = {}
                (s,) = codex.parse(root, audit)
                for call in calls.call_args_list:
                    self.assertTrue(call.args[0].endswith('?mode=ro&immutable=1'))
                    self.assertTrue(call.kwargs['uri'])
            self.assertFalse(s['turns'][0]['usage']['is_observed'])
            self.assertEqual(s['unallocated_usage']['total_tokens'], 100)
            self.assertNotIn('unallocated_usage_events',s)
            self.assertEqual(s['imported_from_id'], 'X')
            self.assertEqual(audit['counts']['empty_or_no_human'], 1)
            self.assertEqual(audit['counts']['headless_exec'], 1)
            self.assertEqual(audit['counts']['subagent'], 1)
            self.assertEqual(audit['counts']['automation'], 1)

    @unittest.skipIf(codex.zstd is None, 'stdlib zstd unavailable')
    def test_compressed_rollout_and_exact_source_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = 'a'*16000
            write_trace(root, [event(1,'response_item',message(text))], compressed=True)
            (s,) = codex.parse(root, {})
            self.assertEqual(s['turns'][0]['user_text'], text)

    def test_known_counter_reset_replay_and_combined_harness_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def snapshot(n):
                return dict(input_tokens=n, cached_input_tokens=0, output_tokens=0, total_tokens=n)
            def count(sec, cumulative, last):
                return event(sec, 'event_msg', dict(type='token_count', info=dict(
                    total_token_usage=snapshot(cumulative), last_token_usage=snapshot(last))))
            envelope = ('# AGENTS.md instructions\n<INSTRUCTIONS>automatic AGENTS.md</INSTRUCTIONS>\n'
                        '<environment_context>automatic</environment_context>\n'
                        '<in-app-browser-context>browser chrome</in-app-browser-context>\n'
                        '## My request for Codex:\nPlease actually read AGENTS.md')
            write_trace(root, [
                event(1,'response_item',message(envelope)), count(2,100,100),
                count(3,140,40), count(4,120,20), count(5,140,40),
                count(6,10,10), count(7,30,20),
            ])
            (s,) = codex.parse(root, {})
            (t,) = s['turns']
            self.assertEqual(t['user_text'], 'Please actually read AGENTS.md')
            self.assertEqual(t['usage']['total_tokens'], 170)

    def test_response_attribution_does_not_price_mixed_cumulative_history(self):
        def snapshot(n):
            return dict(input_tokens=n,cached_input_tokens=0,output_tokens=0,total_tokens=n)
        def used(sec,turn,cumulative,last):
            return event(sec, "token_usage_record", dict(turn_id=turn,
                         thread_token_usage=snapshot(cumulative),usage=snapshot(last)))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_trace(root, [
                event(1,"turn_context",dict(turn_id="t1",model="model-a")),
                event(1,"response_item",message("Do the work")),
                used(2,"t1",100,20), used(3,"t1",100,20),
                event(4,"turn_context",dict(turn_id="t1",model="model-b")),
                used(5,"t1",150,50),
                # No active model for this receipt's explicit native turn.
                used(6,"unseen-turn",160,10),
            ])
            session,=codex.parse(root,{})
            turn,=session["turns"]
            self.assertEqual(turn["usage"]["total_tokens"],150)
            self.assertEqual([(u["model_name"],u["total_tokens"],u["is_single_request"])
                              for u in turn["usage_events"]],
                             [(None,80,False),("model-a",20,True),("model-b",50,True)])
            self.assertEqual(session["unallocated_usage"]["total_tokens"],10)

    def test_legacy_warm_start_counter_needs_response_evidence(self):
        def count_event(sec,n,last):
            def usage(n):
                return {"total_tokens":n,"input_tokens":n,"cached_input_tokens":0,"output_tokens":0}
            return event(sec,"event_msg",{"type":"token_count","info":{
                "total_token_usage":usage(n),"last_token_usage":usage(last)}})
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_trace(root,[event(1,"turn_context",dict(turn_id="t",model="current")),
                             event(1,"response_item",message("go")),count_event(2,100,20),
                             event(3,"response_item",message("done","assistant")),count_event(4,110,10),
                             event(5,"turn_context",dict(turn_id="t",model="new")),count_event(6,120,10)])
            session,=codex.parse(root,{})
            turn,=session["turns"]
            self.assertEqual([(u["model_name"],u["total_tokens"]) for u in turn["usage_events"]],
                             [(None,80),(None,20),("current",10),(None,10)])

    def test_incompatible_last_breakdown_remains_unattributed(self):
        events = codex._usage_events((10,10,0,0,20),(0,0,0,15,15),"model-a","stamp")
        self.assertEqual(len(events),1)
        self.assertIsNone(events[0]["model_name"])
        self.assertEqual(events[0]["total_tokens"],20)
        self.assertFalse(events[0]["is_single_request"])

    def test_rotate_filename_does_not_create_another_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = '00000000-0000-0000-0000-000000000001'
            alias = '00000000-0000-0000-0000-000000000002'
            write_trace(root, [event(1,'response_item',message('First'))], sid=original)
            d = root/'.codex/sessions'
            first = d/f'{original}.jsonl'
            first.rename(d/f'rollout-2026-01-01-{original}.jsonl')
            write_trace(root, [event(5,'response_item',message('Next'))], sid=original)
            first.rename(d/f'rollout-2026-01-02-{alias}.jsonl')
            # The SQLite index of the rotated file uses the physical filename.
            db = sqlite3.connect(root/'.codex/thread_history_1.sqlite')
            db.execute('create table thread_items (thread_id, item_type, item_json, rollout_ordinal, created_at_ms)')
            db.execute('insert into thread_items values (?,?,?,?,?)', (alias, 'userMessage',
                       json.dumps(dict(type='userMessage', content='Next')), 1,1767225605000))
            db.commit()
            db.close()
            audit = {}
            (s,) = codex.parse(root, audit)
            self.assertEqual(s['session_id'], original)
            self.assertEqual([t['user_text'] for t in s['turns']], ['First','Next'])
            self.assertEqual(audit['counts']['rotated_rollout_shards'], 1)

    def test_original_missing_decode_only_converted_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = '[external unsupported block: image]'
            write_trace(root, [
                event(1, 'event_msg', dict(type='task_started', turn_id='external-import-turn-1')),
                event(1, 'response_item', message(text+'\nExplain')),
                event(2, 'event_msg', dict(type='task_started', turn_id='external-import-turn-2')),
                event(2, 'response_item', message('<local-command-stdout>noise</local-command-stdout>')),
                event(3, 'event_msg', dict(type='task_started', turn_id='real-human-turn')),
                event(3, 'response_item', message(text)),
            ])
            (root/'.codex/external_agent_session_imports.json').write_text(json.dumps(dict(records=[
                dict(source_path='/missing/source-uuid.jsonl',content_sha256='digest',imported_thread_id='abc')])))
            (s,) = codex.parse(root, {})
            self.assertEqual(s['import_source_sha256'], 'digest')
            self.assertEqual([(t['user_text'],t['image_count'],t['is_imported_replay']) for t in s['turns']],
                             [('Explain',1,True),(text,0,False)])
