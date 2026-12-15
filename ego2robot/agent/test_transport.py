"""Isolated transport checks. No credential access, live calls, or ledger writes."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from . import astra_client as client


class TransportTests(unittest.TestCase):
    def test_backoff_and_cooldown(self):
        clock = [0.]
        sleeps = []
        def advance(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        failures = [(503,{}),(429,{}),TimeoutError(),(408,{}),(409,{}),
                    (425,{}),(519,{}),(520,{}),ConnectionResetError(),(502,{})]
        with patch.object(client.transport,'call',side_effect=failures) as call, \
             patch.object(client,'dump'), patch.object(client,'_resume_at',0.), \
             patch.object(client.random,'uniform',side_effect=lambda a,b:a), \
             patch.object(client.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(client.time,'sleep',side_effect=advance), patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'502'):
                client.ask({},episode_id='transport-test',stage='test',tag='unit-test')
            self.assertEqual(call.call_count,10)
            self.assertEqual(sleeps,[3.5,6.5,6.5,3.5,12.5,24.5,48.5,90.5,90.5,90.5,90.5])
            for args in call.call_args_list:
                body = args.args[1]
                self.assertEqual(body['model'],'gpt-6.3-astra')
                self.assertEqual(body['reasoning'],{'effort':'max'})
                self.assertEqual(body['input'][0]['content'],client.SYSTEM)
                self.assertGreaterEqual(len(client.SYSTEM),5500)
                self.assertNotIn('max_output_tokens',body)

    def test_perception_schema(self):
        from .perception_agent import ROLES, SHAPES
        from .response_format import PERCEPTION
        obj = PERCEPTION['schema']['properties']['selective_partition']['properties'][
            'active_3d_objects']['items']
        self.assertEqual(obj['properties']['role']['enum'],ROLES)
        self.assertEqual(obj['properties']['shape_primitive']['enum'],SHAPES)
        self.assertFalse(obj['additionalProperties'])
        self.assertEqual(set(obj['required']),set(obj['properties']))

    def test_incomplete_stream(self):
        interrupted = (200,dict(status='incomplete',incomplete_details=dict(reason='stream_timeout')))
        success = (200,dict(model=client.MODEL,reasoning=dict(effort='max'),
                            usage=dict(input_tokens=5,output_tokens=2),
                            output=[dict(content=[dict(type='output_text',text='{}')])]))
        with patch.object(client.transport,'call',side_effect=[interrupted,success]) as call, \
             patch.object(client,'dump'), patch.object(client.time,'sleep'), patch('builtins.print'):
            self.assertEqual(client.ask({},episode_id='test',stage='test',tag='interrupted'),{})
            self.assertEqual(call.call_count,2)
            for args in call.call_args_list:
                self.assertNotIn('max_output_tokens',args.args[1])

    def test_no_model_fallback(self):
        for result in [(401,{}),(200,{'model':'different'}),(200,{'reasoning':{'effort':'high'}})]:
            with patch.object(client.transport,'call',return_value=result) as call, \
                 patch.object(client,'dump'), patch('builtins.print'):
                with self.assertRaises(RuntimeError):
                    client.ask({},episode_id='transport-test',stage='test',tag='unit-test')
                self.assertEqual(call.call_count,1)

    def test_slots(self):
        gate = threading.Barrier(client.MAX_CONCURRENCY+1)
        release = threading.Event()
        def hold():
            with client.gateway_slot():
                gate.wait(timeout=5)
                release.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=client.MAX_CONCURRENCY) as pool:
            jobs = [pool.submit(hold) for i in range(client.MAX_CONCURRENCY)]
            gate.wait(timeout=5)
            try:
                self.assertFalse(client._SLOTS.acquire(blocking=False))
            finally:
                release.set()
            for job in jobs:
                job.result()


class ResponsesTests(unittest.TestCase):
    def test_sse(self):
        from io import BytesIO
        decode = client.transport._response
        self.assertEqual(decode(BytesIO(b'event: ping\n\ndata: {"type":"response.completed",\n'
                                         b'data: "response":{"status":"completed"}}\n\n')),
                         {"status": "completed"})
        for stream in (b'', b'data: [DONE]\n\n', b': ping\n\n'):
            self.assertEqual(decode(BytesIO(stream))["status"], "incomplete")
        self.assertEqual(decode(BytesIO(b'data: {"type":"error"}\n\n'))["status"], "failed")

    def test_base_and_redirects(self):
        import os
        from uuid import uuid4
        # Mock credentials and connection, including a redirect with a body.
        with patch.dict(os.environ, {"OPENAI_API_KEY": uuid4().hex}, clear=True), \
                patch.object(client.transport, "HTTPSConnection") as connect:
            for origin in ("", "http://example.invalid", "https://user@example.invalid",
                           "https://example.invalid?x=1", "https://example.invalid#abc"):
                os.environ["ASTRA_BASE_URL"] = origin
                with self.assertRaises(ValueError):
                    client.transport.call("/v1/responses", {}, 1)
            connect.assert_not_called()
            conn = connect.return_value
            conn.getresponse.return_value.status = 307
            for suffix in ("", "/", "/v1", "/v1/"):
                os.environ["ASTRA_BASE_URL"] = "https://example.invalid/prefix" + suffix
                self.assertEqual(client.transport.call("/v1/responses", {}, 1), (307, {}))
                self.assertEqual(conn.request.call_args.args[:2], ("POST", "/prefix/v1/responses"))
            self.assertEqual(conn.request.call_count, 4)
            self.assertEqual(conn.close.call_count, 4)
