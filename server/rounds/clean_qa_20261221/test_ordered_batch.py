from types import SimpleNamespace
import unittest
from swarm.ordered_batch_v2 import submit


class Queue:
    def __init__(self):
        self.llm_engine = self.engine_core = self
        self.events = []
        self.busy = False
        self.ids = ["8-facedead", "9-7999effa"]
        self.outputs = [SimpleNamespace(request_id=str(i+8),prompt_token_ids=[i]) for i in range(2)]

    def has_unfinished_requests(self): return self.busy

    def call_utility(self,*args): self.events.append(args)

    def enqueue(self, prompts, params, **opts):
        self.events.append("enqueue")
        if not params: raise ValueError("synthetic failure")
        return self.ids

    def wait_for_completion(self, **opts):
        self.events.append("wait")
        return self.outputs


class TestBatch(unittest.TestCase):
    def setUp(self):
        self.prompts = [{"prompt_token_ids":[i]} for i in range(2)]
        self.q = Queue()

    def test_fifo(self):
        self.assertEqual(submit(self.q,self.prompts,[1,2]),self.q.outputs)
        self.assertEqual(self.q.events,[("pause_scheduler","keep",False),"enqueue",("resume_scheduler",),"wait"])

    def test_error_resumes(self):
        with self.assertRaises(ValueError): submit(self.q,self.prompts,[])
        self.assertEqual(self.q.events[-1],("resume_scheduler",))

    def test_reordered(self):
        self.q.outputs.reverse()
        with self.assertRaises(RuntimeError): submit(self.q,self.prompts,[1,2])

    def test_duplicate(self):
        self.q.ids[0] = "9-eaaaeaaa"
        with self.assertRaises(RuntimeError): submit(self.q,self.prompts,[1,2])

    def test_prompt_drift(self):
        self.q.outputs[0].prompt_token_ids = [99]
        with self.assertRaises(RuntimeError): submit(self.q,self.prompts,[1,2])

    def test_outstanding(self):
        self.q.busy = True
        with self.assertRaises(RuntimeError): submit(self.q,self.prompts,[1,2])
        self.assertEqual(self.q.events,[])
