"""The broker forwards only chat to a fixed CPU mock, never another service."""
import dataclasses
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import threading
import unittest
from fcg_runner.runner import ChatBroker, Limits, broker_cost, run_candidate, system_runtime
from swarm.runtime import ROOT

PROBES = ROOT / "results/runner/sandbox_probe"



CLIENT = '''import os,json
writer=os.fdopen(int(os.environ['FCG_REQUEST_FD']),'w')
reader=os.fdopen(int(os.environ['FCG_RESPONSE_FD']),'r')
writer.write(json.dumps(REQUEST)+'\\n');writer.flush()
print(reader.readline().strip())
'''


class BrokerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = system_runtime()
        cls.requests = []
        cls.results = []
        class Mock(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                cls.requests.append({'path':self.path, 'body':body})
                text = body['messages'][0]['content']
                result = {'choices':[{'message':{'content':'mock reply'}}],
                          'usage':{'prompt_tokens':3,'completion_tokens':2}}
                if text == 'malformed-content':
                    result['choices'][0]['message']['content'] = None
                if text == 'missing-usage':
                    result.pop('usage')
                if text == 'invalid-usage':
                    result['usage'] = {'prompt_tokens':-1,'completion_tokens':True}
                encoded = b'{' if text == 'malformed-json' else json.dumps(result).encode()
                self.send_response(503 if text == 'http-fail' else 200)
                self.send_header('Content-Length',str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
        cls.server = HTTPServer(('127.0.0.1',0),Mock)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    def run_request(self, request):
        broker = ChatBroker(self.server.server_port, 'cpu-mock-only', max_tokens=16, cpu_mock=True)
        source = 'REQUEST='+repr(request)+'\n'+CLIENT
        result = run_candidate(source, PROBES / 'sandbox', broker=broker, runtime=self.runtime,
                               limits=dataclasses.replace(Limits(),wall_seconds=1))
        self.results.append({'test':self.id(), **result})
        return result, broker

    def test_chat_through_pipes(self):
        request = {'messages':[{'role':'user','content':'hello'}]}
        result, broker = self.run_request(request)
        self.assertEqual(result['status'],'ok',result)
        self.assertEqual(json.loads(result['stdout']),{'content':'mock reply'})
        self.assertEqual(self.requests[-1], {'path':'/v1/chat/completions','body':{
            'model':'cpu-mock-only', 'messages':request['messages'], 'max_tokens':16,
            'temperature':0, 'stream':False}})
        self.assertEqual(broker.records[0]['usage']['prompt_tokens'],3)

    def test_destination_model_tool_and_schema_injection(self):
        valid = {'messages':[{'role':'user','content':'hello'}]}
        before = len(self.requests)
        for extra in [{'url':'http://127.0.0.1:1'}, {'model':'another-model'},
                      {'tools':[]}, {'headers':{}}, {'max_tokens':999999}]:
            result, _ = self.run_request({**valid, **extra})
            self.assertEqual(result['failure'],'broker_rejected',result)
        for request in [[], {'messages':[]}, {'messages':[{'role':'tool','content':'x'}]},
                        {'messages':[{'role':'user','content':{'url':'x'}}]}]:
            result, _ = self.run_request(request)
            self.assertEqual(result['failure'],'broker_rejected',result)
        self.assertEqual(len(self.requests),before)

    def test_call_limit_and_malformed_json(self):
        broker = ChatBroker(self.server.server_port,'cpu-mock-only', cpu_mock=True)
        source = '''import os,json
w=os.fdopen(int(os.environ['FCG_REQUEST_FD']),'w');r=os.fdopen(int(os.environ['FCG_RESPONSE_FD']),'r')
for i in range(5):
    w.write(json.dumps({'messages':[{'role':'user','content':'hello'}]})+'\\n');w.flush();r.readline()
'''
        result = run_candidate(source,PROBES / 'sandbox',broker=broker,runtime=self.runtime,
                               limits=dataclasses.replace(Limits(),wall_seconds=1))
        self.results.append({'test':self.id(), **result})
        self.assertEqual(result['failure'],'call_limit',result)
        self.assertEqual(len(broker.records),4)
        result = run_candidate('import os;os.write(int(os.environ["FCG_REQUEST_FD"]),b"not-json\\n")',
                               PROBES / 'sandbox',broker=broker,runtime=self.runtime)
        self.results.append({'test':self.id(), **result})
        self.assertEqual(result['failure'],'broker_rejected',result)

    def test_unterminated_request_is_failure(self):
        result = run_candidate('import os;os.write(int(os.environ["FCG_REQUEST_FD"]),b"{")',
                               PROBES / 'sandbox', runtime=self.runtime)
        self.results.append({'test':self.id(), **result})
        self.assertEqual(result['failure'],'incomplete_request',result)

    def test_failure_usage_and_recovery(self):
        for content in ['http-fail','malformed-json','malformed-content']:
            result, broker = self.run_request({'messages':[{'role':'user','content':content}]})
            self.assertEqual(result['failure'],'broker_rejected')
            self.assertEqual(len(broker.records),1)
            row = broker.records[0]
            self.assertEqual(row['status'],'failed')
            self.assertTrue(row['forwarded'])
            self.assertGreaterEqual(row['wall_seconds'],0)
            cost = result['broker_cost']
            if content == 'malformed-content':
                self.assertEqual(cost['prompt_tokens'],3)
                self.assertEqual(cost['completion_tokens'],2)
            else:
                self.assertIsNone(cost['prompt_tokens'])
                self.assertEqual(cost['missing_prompt_tokens_calls'],1)
            # Same broker can continue, and next evaluation excludes old costs.
            source = 'REQUEST='+repr({'messages':[{'role':'user','content':'hello'}]})+'\n'+CLIENT
            following = run_candidate(source,PROBES / 'sandbox',broker=broker,runtime=self.runtime)
            self.results.append({'test':self.id(),**following})
            self.assertEqual(following['status'],'ok',following)
            self.assertEqual(following['broker_cost']['attempts'],1)
            self.assertEqual(len(broker.records),2)

    def test_missing_or_invalid_usage_is_unknown(self):
        for content in ['missing-usage','invalid-usage']:
            result, _ = self.run_request({'messages':[{'role':'user','content':content}]})
            self.assertEqual(result['status'],'ok')
            self.assertIsNone(result['broker_cost']['prompt_tokens'])
            self.assertIsNone(result['broker_cost']['completion_tokens'])
            self.assertEqual(result['gpu_seconds'],0)

    def test_timeout_and_rejection_accounting(self):
        from unittest.mock import patch
        broker = ChatBroker(self.server.server_port,'cpu-mock-only',cpu_mock=True)
        request = {'messages':[{'role':'user','content':'hello'}]}
        with patch('http.client.HTTPConnection.request',side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                broker(request,1)
        with self.assertRaises(ValueError):
            broker({'model':'forbidden'},1)
        with self.assertRaises(ValueError):
            broker(request,0)
        cost = broker_cost(broker.records)
        self.assertEqual(cost['attempts'],3)
        self.assertEqual(cost['forwarded'],1)
        self.assertEqual(cost['failed'],3)
        self.assertIsNone(cost['prompt_tokens'])
        self.assertEqual(cost['gpu_seconds'],0)
        self.assertEqual(broker.records[0]['error_type'],'TimeoutError')
        # HTTP time must never masquerade as measured GPU allocation time.
        unknown_gpu = dict(broker.records[0],cpu_mock=False,gpu_seconds=None)
        self.assertIsNone(broker_cost([unknown_gpu])['gpu_seconds'])

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()
        from swarm.runtime import write_json
        write_json(PROBES / 'broker_probes.json', {'records':cls.results,
                                                       'mock_requests':cls.requests})
