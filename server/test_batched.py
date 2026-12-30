"""Batched HTTP server tests: fast mock tests (no model/DLL) + real-model tests
(skipped if weights/DLL/gcc are missing).

Run from repo root:  python -m pytest server/test_batched.py -q
Real-model tests need LUT_BITNET_MODEL_DIR (or models/_cache/bitnet-2b4t),
build/bitnet_lut.dll and service/build/bitnet_service.dll (or gcc to build it).
"""
import contextlib
import http.client
import json
import os
import shutil
import socket
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server import batched_server as bs  # noqa: E402
from server import http_server as hs  # noqa: E402
from server.test_http import _model_available, http_req, post_json  # noqa: E402


# --------------------------------------------------------------------------- mocks
class _Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return _Enc([10 + (ord(c) % 90) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return ''.join('<%d>' % int(t) for t in ids)


class FakeEngine:
    max_S = 192
    cap = 224
    max_slots = 8
    kv_bytes_per_block = 2457600
    kv_pool_bytes = 0
    kv_bytes_per_token = 153600


class FakeScheduler:
    """Stand-in for service.run_schedule_svc: deterministic tokens from prompt ids."""

    def __init__(self, delay=0.0, block=False, fail_times=0, token_delay=0.0):
        self.delay = delay
        self.block = block
        self.fail_times = fail_times
        self.token_delay = token_delay
        self.gate = threading.Event()
        self.started = threading.Event()
        self.calls = []
        self._mu = threading.Lock()

    @staticmethod
    def gen_for(ids, g):
        base = (sum(ids) % 97) + 1
        return [base + j for j in range(g)]

    def __call__(self, eng, prompts, Gs, **kw):
        with self._mu:
            self.calls.append({'prompts': [list(p) for p in prompts],
                               'Gs': [int(g) for g in Gs], 'kw': dict(kw)})
        self.started.set()
        if self.block:
            assert self.gate.wait(15), 'test gate was not released'
        if self.delay:
            time.sleep(self.delay)
        with self._mu:
            if self.fail_times > 0:
                self.fail_times -= 1
                raise RuntimeError('scheduler boom')
        on_token = kw.get('on_token')
        rows = []
        for i, (p, g) in enumerate(zip(prompts, Gs)):
            gen = self.gen_for(p, g)
            if on_token is not None:
                for j, tok in enumerate(gen):
                    if self.token_delay:
                        time.sleep(self.token_delay)
                    on_token(i, tok, {'phase': 'prefill' if j == 0 else 'decode',
                                      'step': j, 'pos': len(p) + j, 'token_index': j,
                                      'done': j == len(gen) - 1,
                                      't': time.perf_counter()})
            rows.append({
                'idx': i, 'prompt_tokens': len(p), 'max_new_tokens': g,
                'gen_tokens': len(gen), 'gen': gen, 'hit_tokens': 0,
                'ttft_ms': 5.0, 'ttft_service_ms': 5.0, 'queue_ms': 0.0,
                'latency_ms': 10.0, 'itl_ms': 1.0, 'prefill_chunks': 1,
                'decode_steps': max(0, g - 1), 'finish_time_s': 0.01,
            })
        return {'summary': {'makespan_s': 0.01}, 'requests': rows}


@contextlib.contextmanager
def running_batched(schedule=None, engine=None, tokenizer=None, **kw):
    engine = engine or FakeEngine()
    tokenizer = tokenizer or FakeTokenizer()
    kw.setdefault('threads', 2)
    kw.setdefault('batch_size', 8)
    kw.setdefault('max_wait_ms', 30)
    kw.setdefault('max_new_tokens_limit', 64)
    httpd = bs.create_server(engine, tokenizer, '127.0.0.1', 0, schedule_fn=schedule, **kw)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    host, port = httpd.server_address[:2]
    try:
        yield httpd, host, port, 'http://%s:%d' % (host, port)
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(5)


def expected_ids(prompt, g, add_bos=True):
    ids = [10 + (ord(c) % 90) for c in prompt]
    if add_bos:
        ids = [bs.BOS_ID] + ids
    return FakeScheduler.gen_for(ids, g), len(ids)


def wait_until(pred, timeout=5.0, step=0.005):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


# --------------------------------------------------------------------------- mock tests
def test_health_fields():
    with running_batched(FakeScheduler(), threads=3, max_wait_ms=10) as (_, _, _, base):
        st, hdrs, body = http_req(base, 'GET', '/health')
        assert st == 200 and 'application/json' in hdrs['Content-Type']
        d = json.loads(body)
        assert d['status'] == 'ok' and d['batched'] is True
        assert d['model'] == 'bitnet-2b4t' and d['threads'] == 3
        assert d['queue'] == 0 and d['busy_batch'] == 0
        assert 'version' in d


def test_validation_error_codes():
    sched = FakeScheduler()
    with running_batched(sched, threads=2, max_wait_ms=10) as (_, host, _, base):
        for body in ({}, {'prompt': ''}, {'prompt': '   '}, {'prompt': 5},
                     {'prompt': 'x', 'max_new_tokens': 0},
                     {'prompt': 'x', 'max_new_tokens': -1},
                     {'prompt': 'x', 'max_new_tokens': 65},
                     {'prompt': 'x', 'max_new_tokens': 1.5},
                     {'prompt': 'x', 'stream': 'true'},
                     {'prompt': 'x', 'add_bos': 1}):
            st, _, d = post_json(base, body)
            assert st == 400 and 'error' in d, body
        st, _, d = post_json(base, None, raw=b'{bad json')
        assert st == 400 and 'error' in d
        # prompt > max_S (192 tokens with BOS)
        st, _, d = post_json(base, {'prompt': 'x' * 200, 'max_new_tokens': 2})
        assert st == 400 and 'max_S=192' in d['error']
        # prompt + G + 1 > cap (224): 190 chars + BOS = 191, G=40 -> 232 > 224
        st, _, d = post_json(base, {'prompt': 'a' * 190, 'max_new_tokens': 40})
        assert st == 400 and 'cap 224' in d['error']
        # same prompt with add_bos=false and small G is accepted
        st, _, d = post_json(base, {'prompt': 'a' * 190, 'max_new_tokens': 2,
                                    'add_bos': False})
        assert st == 200 and d['prompt_tokens'] == 190
        # 413: body over 1 MiB
        st, _, d = post_json(base, {'prompt': 'x' * ((1 << 20) + 10)})
        assert st == 413 and 'error' in d
        # 404 unknown path
        st, _, _ = http_req(base, 'GET', '/nope')
        assert st == 404
        st, _, _ = http_req(base, 'POST', '/nope', obj={'prompt': 'x'})
        assert st == 404
        # 405 wrong method with Allow
        st, hdrs, _ = http_req(base, 'GET', '/generate')
        assert st == 405 and 'POST' in hdrs.get('Allow', '')
        st, hdrs, _ = http_req(base, 'POST', '/health', obj={})
        assert st == 405 and 'GET' in hdrs.get('Allow', '')
        for method in ('PUT', 'DELETE', 'PATCH', 'OPTIONS'):
            st, _, _ = http_req(base, method, '/generate', obj={'prompt': 'x'})
            assert st == 405, method
        # /health still ok; no scheduler calls from rejected requests
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200
        assert len(sched.calls) == 1  # only the accepted add_bos=false request


def test_missing_content_length_400():
    with running_batched(FakeScheduler(), max_wait_ms=10) as (_, host, port, base):
        c = http.client.HTTPConnection(host, port, timeout=5)
        c.putrequest('POST', '/generate')
        c.putheader('Content-Type', 'application/json')
        c.endheaders()
        r = c.getresponse()
        assert r.status == 400
        r.read()
        c.close()


def test_post_header_guards_and_api_key():
    sched = FakeScheduler()
    body = {'prompt': 'hi', 'max_new_tokens': 2}
    with running_batched(sched, max_wait_ms=10) as (_, host, port, base):
        st, _, d = post_json(base, body, content_type=None)
        assert st == 415 and 'error' in d
        st, _, d = post_json(base, body, content_type='text/plain')
        assert st == 415 and 'error' in d
        st, _, d = post_json(base, body, headers={'Origin': 'http://evil.example'})
        assert st == 403 and 'error' in d
        c = http.client.HTTPConnection(host, port, timeout=5)
        raw = json.dumps(body).encode()
        c.putrequest('POST', '/generate', skip_host=True)
        c.putheader('Host', 'evil.example')
        c.putheader('Origin', 'http://evil.example')
        c.putheader('Content-Type', 'application/json')
        c.putheader('Content-Length', str(len(raw)))
        c.endheaders(raw)
        r = c.getresponse()
        assert r.status == 403
        r.read()
        c.close()
        st, _, d = post_json(base, body,
                             headers={'Origin': 'http://127.0.0.1:%d' % port})
        assert st == 200 and d['token_ids'] == expected_ids('hi', 2)[0]
        assert len(sched.calls) == 1
    with running_batched(FakeScheduler(), max_wait_ms=10, api_key='secret') as (_, _, _, base):
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200
        st, _, _ = post_json(base, body)
        assert st == 401
        st, _, _ = post_json(base, body, headers={'Authorization': 'Bearer wrong'})
        assert st == 401
        st, _, _ = post_json(base, body, headers={'Authorization': 'Bearer secret'})
        assert st == 200
        st, _, _ = post_json(base, body, headers={'X-API-Key': 'secret'})
        assert st == 200


def test_max_connections_1_second_gets_503():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_connections=1) as (_, _, _, base):
        out1 = []
        t1 = threading.Thread(target=lambda: out1.append(
            post_json(base, {'prompt': 'first', 'max_new_tokens': 2})))
        t1.start()
        assert sched.started.wait(5)
        st, _, d = post_json(base, {'prompt': 'second', 'max_new_tokens': 2}, timeout=5)
        assert st == 503 and 'connections' in d['error']
        sched.gate.set()
        t1.join(10)
        assert out1 and out1[0][0] == 200
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200


def test_reject_queue_nonblocking():
    httpd = hs.BoundedThreadingHTTPServer(('127.0.0.1', 0), hs.Handler, max_connections=1)
    started, release = threading.Event(), threading.Event()
    orig_reject = httpd._reject_connection

    def slow_reject(sock):
        started.set()
        release.wait(2.0)

    httpd._reject_connection = slow_reject
    socks = [socket.socketpair(), socket.socketpair()]
    try:
        httpd._conn_sem.acquire()
        t0 = time.perf_counter()
        httpd.process_request(socks[0][0], ('127.0.0.1', 0))
        assert time.perf_counter() - t0 < 0.1
        assert started.wait(1.0)
        t0 = time.perf_counter()
        httpd.process_request(socks[1][0], ('127.0.0.1', 0))
        assert time.perf_counter() - t0 < 0.1
    finally:
        release.set()
        httpd.server_close()
        httpd._reject_connection = orig_reject
        for a, b in socks:
            for s in (a, b):
                try:
                    s.close()
                except OSError:
                    pass


def test_server_close_race_closes_late_rejected_socket():
    httpd = hs.BoundedThreadingHTTPServer(('127.0.0.1', 0), hs.Handler, max_connections=1)
    started, release = threading.Event(), threading.Event()

    def slow_reject(sock):
        started.set()
        release.wait(2.0)

    httpd._reject_connection = slow_reject
    socks = [socket.socketpair(), socket.socketpair()]
    t_close = None
    try:
        httpd._conn_sem.acquire()
        httpd.process_request(socks[0][0], ('127.0.0.1', 0))
        assert started.wait(1.0)
        t_close = threading.Thread(target=httpd.server_close)
        t_close.start()
        assert wait_until(lambda: getattr(httpd, '_reject_closing', False), 1.0)
        t0 = time.perf_counter()
        httpd.process_request(socks[1][0], ('127.0.0.1', 0))
        assert time.perf_counter() - t0 < 0.1
        socks[1][1].settimeout(1.0)
        assert socks[1][1].recv(1) == b''
    finally:
        release.set()
        if t_close is not None:
            t_close.join(3.0)
            assert not t_close.is_alive()
        else:
            httpd.server_close()
        for a, b in socks:
            for s in (a, b):
                try:
                    s.close()
                except OSError:
                    pass


def test_queue_timeout_503_worker_survives():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         queue_timeout_ms=50) as (_, _, _, base):
        out1 = []
        t1 = threading.Thread(target=lambda: out1.append(
            post_json(base, {'prompt': 'first', 'max_new_tokens': 2})))
        t1.start()
        assert sched.started.wait(5)
        t0 = time.perf_counter()
        st, _, d = post_json(base, {'prompt': 'second', 'max_new_tokens': 2})
        dt = time.perf_counter() - t0
        assert st == 503 and 'queue wait timeout exceeded' in d['error']
        assert 0.02 <= dt < 2.0, dt
        assert json.loads(http_req(base, 'GET', '/health')[2])['queue'] == 0
        sched.gate.set()
        t1.join(10)
        assert out1 and out1[0][0] == 200
        assert len(sched.calls) == 1
        # queued request was removed, not batch-processed; worker still alive
        st, _, d = post_json(base, {'prompt': 'third', 'max_new_tokens': 2})
        assert st == 200 and d['token_ids'] == expected_ids('third', 2)[0]
        assert len(sched.calls) == 2
        assert sched.calls[0]['prompts'] == [[bs.BOS_ID] + [10 + (ord(c) % 90)
                                                           for c in 'first']]
        assert sched.calls[1]['prompts'] == [[bs.BOS_ID] + [10 + (ord(c) % 90)
                                                           for c in 'third']]


def test_cancelled_request_before_collect_takes_no_slot():
    sched = FakeScheduler()
    app = bs.BatchedApp(FakeEngine(), FakeTokenizer(), threads=2, batch_size=1,
                        max_wait_ms=10, schedule_fn=sched)
    cancelled = bs._Request([1, 2, 3], 2, stream=True)
    cancelled.cancelled = True
    app._enqueue(cancelled)
    app.start()
    try:
        result = app.submit([4, 5], 2)
        assert result['token_ids'] == FakeScheduler.gen_for([4, 5], 2)
        assert len(sched.calls) == 1 and sched.calls[0]['prompts'] == [[4, 5]]
        assert cancelled.status == 503 and cancelled.event.is_set()
    finally:
        app.stop()


def test_eight_concurrent_requests_form_one_batch():
    sched = FakeScheduler()
    prompts = ['alpha', 'beta gamma', 'delta epsilon zeta', 'eta',
               'theta iota kappa lambda', 'mu nu', 'xi omicron pi', 'rho sigma tau upsilon']
    gs = [3, 5, 4, 6, 2, 7, 3, 5]
    with running_batched(sched, threads=4, batch_size=8, max_wait_ms=500,
                         max_new_tokens_limit=32) as (_, _, _, base):
        barrier = threading.Barrier(8)
        results = [None] * 8

        def call(i):
            barrier.wait(10)
            results[i] = post_json(base, {'prompt': prompts[i], 'max_new_tokens': gs[i]})

        ths = [threading.Thread(target=call, args=(i,)) for i in range(8)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        for st, _, d in results:
            assert st == 200, d
        assert len(sched.calls) == 1, 'expected one batch, got %d' % len(sched.calls)
        call0 = sched.calls[0]
        assert len(call0['Gs']) == 8
        assert sorted(call0['Gs']) == sorted(gs)
        kw = call0['kw']
        assert kw['policy'] == 'refill' and kw['chunk_size'] == 0
        assert kw['admit_order'] == 'longest' and kw['batch_cap'] == 8
        assert kw['nthreads'] == 4 and kw['eos'] == bs.EOS_ID and kw['cache'] is None
        for i, (st, _, d) in enumerate(results):
            exp, ntok = expected_ids(prompts[i], gs[i])
            assert st == 200
            assert d['token_ids'] == exp
            assert d['text'] == ''.join('<%d>' % t for t in exp)
            assert d['prompt_tokens'] == ntok
            assert d['stop_reason'] == 'length'
            assert d['batch_size'] == 8
            assert d['ms'] > 0 and d['ms_per_token'] > 0 and d['tokens_per_s'] > 0
            assert d['ttft_ms'] >= 0
            for key in ('text', 'token_ids', 'prompt_tokens', 'ms', 'ms_per_token',
                        'tokens_per_s', 'stop_reason', 'batch_size'):
                assert key in d


def test_add_bos_false_omits_bos_token():
    sched = FakeScheduler()
    with running_batched(sched, max_wait_ms=10) as (_, _, _, base):
        st, _, d = post_json(base, {'prompt': 'hello', 'max_new_tokens': 3,
                                    'add_bos': False})
        assert st == 200
        assert sched.calls[0]['prompts'][0] == [10 + (ord(c) % 90) for c in 'hello']
        exp, ntok = expected_ids('hello', 3, add_bos=False)
        assert d['token_ids'] == exp and d['prompt_tokens'] == ntok


def test_batch_size_splits_requests_into_multiple_batches():
    sched = FakeScheduler(delay=0.15)
    with running_batched(sched, threads=2, batch_size=4, max_wait_ms=100,
                         max_new_tokens_limit=16) as (_, _, _, base):
        barrier = threading.Barrier(8)
        results = [None] * 8

        def call(i):
            barrier.wait(10)
            results[i] = post_json(base, {'prompt': 'p%d' % i, 'max_new_tokens': 2})

        ths = [threading.Thread(target=call, args=(i,)) for i in range(8)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        assert all(r[0] == 200 for r in results), results
        sizes = [len(c['Gs']) for c in sched.calls]
        assert sorted(sizes) == [4, 4], sizes
        assert all(d['batch_size'] == 4 for _, _, d in results)
        assert sorted(d['token_ids'][0] for _, _, d in results) == \
            sorted(expected_ids('p%d' % i, 2)[0][0] for i in range(8))


def test_single_request_batch_size_one():
    sched = FakeScheduler()
    with running_batched(sched, batch_size=8, max_wait_ms=30) as (_, _, _, base):
        st, _, d = post_json(base, {'prompt': 'solo', 'max_new_tokens': 2})
        assert st == 200 and d['batch_size'] == 1
        assert len(sched.calls) == 1 and len(sched.calls[0]['Gs']) == 1


def test_health_while_busy():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_queue=8) as (_, _, _, base):
        res1 = []

        def call1():
            res1.append(post_json(base, {'prompt': 'first', 'max_new_tokens': 2}))

        t1 = threading.Thread(target=call1)
        t1.start()
        assert sched.started.wait(5)
        t0 = time.perf_counter()
        st, _, body = http_req(base, 'GET', '/health')
        dt = time.perf_counter() - t0
        d = json.loads(body)
        assert st == 200 and d['status'] == 'ok' and d['batched'] is True
        assert d['busy_batch'] == 1 and d['queue'] == 0
        assert dt < 0.5, 'health must not wait for the batch: %.3fs' % dt

        res2 = []

        def call2():
            res2.append(post_json(base, {'prompt': 'second', 'max_new_tokens': 2}))

        t2 = threading.Thread(target=call2)
        t2.start()
        assert wait_until(lambda: json.loads(http_req(base, 'GET', '/health')[2])['queue'] == 1)
        d = json.loads(http_req(base, 'GET', '/health')[2])
        assert d['busy_batch'] == 1 and d['queue'] == 1
        sched.gate.set()
        t1.join(10)
        t2.join(10)
        assert res1[0][0] == 200 and res2[0][0] == 200


def test_queue_overflow_503():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_queue=1) as (_, _, _, base):
        out1, out2 = [], []
        t1 = threading.Thread(target=lambda: out1.append(
            post_json(base, {'prompt': 'first', 'max_new_tokens': 2})))
        t1.start()
        assert sched.started.wait(5)
        t2 = threading.Thread(target=lambda: out2.append(
            post_json(base, {'prompt': 'second', 'max_new_tokens': 2})))
        t2.start()
        assert wait_until(lambda: json.loads(http_req(base, 'GET', '/health')[2])['queue'] == 1)
        st, hdrs, d = post_json(base, {'prompt': 'third', 'max_new_tokens': 2})
        assert st == 503 and 'queue is full' in d['error']
        assert hdrs.get('Retry-After') == '1'
        sched.gate.set()
        t1.join(10)
        t2.join(10)
        assert out1[0][0] == 200 and out2[0][0] == 200
        # queue drained, next request accepted
        st, _, d = post_json(base, {'prompt': 'fourth', 'max_new_tokens': 2})
        assert st == 200 and d['batch_size'] == 1


def test_scheduler_error_returns_500_and_worker_survives():
    sched = FakeScheduler(fail_times=1)
    with running_batched(sched, batch_size=8, max_wait_ms=10) as (_, _, _, base):
        st, _, d = post_json(base, {'prompt': 'boom', 'max_new_tokens': 2})
        assert st == 500 and 'scheduler boom' in d['error']
        st, _, d = post_json(base, {'prompt': 'ok', 'max_new_tokens': 2})
        assert st == 200 and d['token_ids'] == expected_ids('ok', 2)[0]
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200


def test_client_disconnect_does_not_break_worker():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10) as (_, host, port, base):
        body = json.dumps({'prompt': 'bye', 'max_new_tokens': 2}).encode('utf-8')
        s = socket.create_connection((host, port), timeout=5)
        req = (b'POST /generate HTTP/1.1\r\nHost: localhost\r\n'
               b'Content-Type: application/json\r\nContent-Length: %d\r\n\r\n' % len(body))
        s.sendall(req + body)
        assert sched.started.wait(5), 'request did not reach the worker'
        s.close()  # client hangs up while its request is in the batch
        sched.gate.set()
        assert wait_until(lambda: len(sched.calls) >= 1)
        time.sleep(0.1)
        st, _, d = post_json(base, {'prompt': 'after', 'max_new_tokens': 2})
        assert st == 200 and d['token_ids'] == expected_ids('after', 2)[0]
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200
        assert len(sched.calls) == 2


def test_stop_finishes_current_batch_and_rejects_queued():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_queue=4) as (httpd, _, _, base):
        out1, out2 = [], []
        t1 = threading.Thread(target=lambda: out1.append(
            post_json(base, {'prompt': 'first', 'max_new_tokens': 2})))
        t1.start()
        assert sched.started.wait(5)
        t2 = threading.Thread(target=lambda: out2.append(
            post_json(base, {'prompt': 'second', 'max_new_tokens': 2})))
        t2.start()
        assert wait_until(lambda: json.loads(http_req(base, 'GET', '/health')[2])['queue'] == 1)
        stopper = threading.Thread(target=httpd.app.stop)
        stopper.start()
        assert wait_until(lambda: out2 and out2[0][0] == 503, timeout=5)
        assert 'shutting down' in out2[0][2]['error']
        sched.gate.set()
        stopper.join(10)
        t1.join(10)
        t2.join(10)
        assert out1[0][0] == 200 and len(out1[0][2]['token_ids']) == 2
        st, _, d = post_json(base, {'prompt': 'late', 'max_new_tokens': 2})
        assert st == 503 and 'shutting down' in d['error']


def test_eos_stop_reason():
    class EosScheduler(FakeScheduler):
        @staticmethod
        def gen_for(ids, g):
            return [100, bs.EOS_ID] if g >= 2 else [100]

    with running_batched(EosScheduler(), max_wait_ms=10) as (_, _, _, base):
        st, _, d = post_json(base, {'prompt': 'eos', 'max_new_tokens': 4})
        assert st == 200 and d['token_ids'] == [100, bs.EOS_ID]
        assert d['stop_reason'] == 'eos'


# --------------------------------------------------------------------------- real model
def _service_available():
    if not _model_available():
        return False
    dll = os.path.join(ROOT, 'service', 'build',
                       'bitnet_service.dll' if sys.platform == 'win32' else 'bitnet_service.so')
    if os.path.exists(dll):
        return True
    if os.environ.get('GCC') or os.environ.get('CC') or shutil.which('gcc'):
        return True
    return bool(sys.platform == 'win32' and os.path.exists(r'C:\msys64\ucrt64\bin\gcc.exe'))


@pytest.fixture(scope='module')
def real_env():
    if not _service_available():
        pytest.skip('BitNet model dir, DLL or gcc not available')
    from lut_bitnet import Runtime
    engine, tok, cache = bs.load_backend(threads=6, kv_dtype='fp32',
                                         cache_blocks=32, prefix_len=0)
    rt = Runtime(threads=6)
    httpd = bs.create_server(engine, tok, '127.0.0.1', 0, threads=6, batch_size=8,
                             max_wait_ms=250, max_new_tokens_limit=64, max_queue=32,
                             cache=cache, kv_dtype='fp32')
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    host, port = httpd.server_address[:2]
    base = 'http://%s:%d' % (host, port)
    # warmup: loads LUT codes into cache and initializes the OpenMP pool
    st, _, _ = post_json(base, {'prompt': 'The capital of France is', 'max_new_tokens': 2})
    assert st == 200
    try:
        yield rt, tok, httpd, host, port, base
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(5)
        rt.close()


REAL_PROMPTS = [
    'The capital of France is',
    'Once upon a time',
    '2 + 2 =',
    'In the beginning God created the heaven and the earth.',
]


def test_real_health(real_env):
    _, _, _, _, _, base = real_env
    st, _, body = http_req(base, 'GET', '/health')
    d = json.loads(body)
    assert st == 200 and d['status'] == 'ok' and d['batched'] is True
    assert d['model'] == 'bitnet-2b4t' and d['threads'] == 6 and 'version' in d


def test_real_greedy_matches_runtime(real_env):
    rt, _, _, _, _, base = real_env
    cases = [(p, True) for p in REAL_PROMPTS] + [(REAL_PROMPTS[0], False)]
    for prompt, add_bos in cases:
        exp = rt.generate(prompt, max_new_tokens=8, threads=6, add_bos=add_bos)
        st, _, d = post_json(base, {'prompt': prompt, 'max_new_tokens': 8,
                                    'add_bos': add_bos})
        assert st == 200, d
        assert d['token_ids'] == exp.token_ids, (prompt, add_bos, d['token_ids'], exp.token_ids)
        assert d['text'] == exp.text
        assert d['prompt_tokens'] == exp.prompt_tokens
        assert d['stop_reason'] == exp.stop_reason
        assert d['batch_size'] >= 1 and d['ms'] > 0 and d['ttft_ms'] >= 0


def test_real_concurrent_batch_matches_runtime(real_env):
    rt, _, _, _, _, base = real_env
    prompts = ['The capital of France is',
               'Write a short sentence about the sea and the sky.',
               'Once upon a time there was a small robot that',
               'List three colors:',
               'In the beginning God created the heaven and the earth. ' * 3,
               '2 + 2 =',
               'The quick brown fox jumps over the lazy dog. The quick brown fox',
               'Question: what is the capital of Japan? Answer:']
    G = 6
    expected = [rt.generate(p, max_new_tokens=G, threads=6, add_bos=True).token_ids
                for p in prompts]
    barrier = threading.Barrier(len(prompts))
    results = [None] * len(prompts)

    def call(i):
        barrier.wait(20)
        results[i] = post_json(base, {'prompt': prompts[i], 'max_new_tokens': G})

    ths = [threading.Thread(target=call, args=(i,)) for i in range(len(prompts))]
    for t in ths:
        t.start()
    for t in ths:
        t.join(120)
    sizes = []
    for i, (st, _, d) in enumerate(results):
        assert st == 200, d
        assert d['token_ids'] == expected[i], (i, prompts[i])
        sizes.append(d['batch_size'])
    assert max(sizes) >= 2, 'expected concurrent requests to be batched, got %r' % (sizes,)
    assert len(set(sizes)) >= 1


def test_real_prompt_limits_400(real_env):
    _, tok, _, _, _, base = real_env
    long_prompt = 'word ' * 300  # > 192 tokens
    st, _, d = post_json(base, {'prompt': long_prompt, 'max_new_tokens': 2})
    assert st == 400 and 'max_S=192' in d['error']
    # prompt fits max_S, but prompt + max_new_tokens + 1 exceeds cap (limit is 64)
    prompt = 'a ' * 170
    n = len(tok.encode(prompt, add_special_tokens=False).ids) + 1
    assert 160 <= n <= 192
    st, _, d = post_json(base, {'prompt': prompt, 'max_new_tokens': 64})
    assert st == 400 and 'cap 224' in d['error']
    # stream=true is now accepted (SSE); see test_batched_stream.py
