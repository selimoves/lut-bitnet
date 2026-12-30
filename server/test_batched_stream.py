"""Streaming (SSE) tests for server/batched_server.py: mock tests (no model) + real-model
tests (skipped if weights/DLL/gcc are missing).

Run from repo root:  python -m pytest server/test_batched_stream.py -q
"""
import http.client
import json
import os
import socket
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server import batched_server as bs  # noqa: E402
from server.test_batched import (  # noqa: E402
    FakeEngine, FakeScheduler, FakeTokenizer, _service_available, expected_ids,
    running_batched, wait_until)
from server.test_http import http_req, post_json  # noqa: E402


def stream_request(host, port, body, timeout=60, on_event=None):
    """POST /generate with stream=true. Returns (status, ctype, events) where events is a
    list of (event_name, data, perf_counter_time) for 200, or parsed JSON for errors."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request('POST', '/generate', body=json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        resp = conn.getresponse()
        ctype = resp.getheader('Content-Type', '')
        if resp.status != 200:
            raw = resp.read()
            return resp.status, ctype, json.loads(raw.decode('utf-8'))
        events = []
        ev, data_lines = None, []
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode('utf-8').rstrip('\r\n')
            if text == '':
                if ev is not None:
                    item = (ev, json.loads('\n'.join(data_lines)), time.perf_counter())
                    events.append(item)
                    if on_event is not None:
                        on_event(*item)
                ev, data_lines = None, []
            elif text.startswith('event: '):
                ev = text[len('event: '):]
            elif text.startswith('data: '):
                data_lines.append(text[len('data: '):])
        return resp.status, ctype, events
    finally:
        conn.close()


def tokens_of(events):
    out = []
    for ev, data, _ in events:
        if ev == 'token':
            out.append(data)
    return out


def done_of(events):
    done = [data for ev, data, _ in events if ev == 'done']
    assert len(done) == 1, events
    return done[0]


def errors_of(events):
    return [data for ev, data, _ in events if ev == 'error']


def _stream_collect(host, port, body, out, idx=0):
    out[idx] = stream_request(host, port, body)


# --------------------------------------------------------------------------- mock tests
def test_stream_sse_format_and_done_matches_nonstream():
    sched = FakeScheduler()
    with running_batched(sched, max_wait_ms=10) as (_, host, port, base):
        st, _, d = post_json(base, {'prompt': 'hello', 'max_new_tokens': 5})
        assert st == 200
        st, ctype, events = stream_request(host, port,
                                           {'prompt': 'hello', 'max_new_tokens': 5,
                                            'stream': True})
        assert st == 200 and 'text/event-stream' in ctype
        toks = tokens_of(events)
        assert [t['index'] for t in toks] == [0, 1, 2, 3, 4]
        assert [t['token_id'] for t in toks] == d['token_ids']
        assert ''.join(t['text'] for t in toks) == d['text']
        assert events[-1][0] == 'done'
        assert not errors_of(events)
        done = done_of(events)
        for key in ('text', 'token_ids', 'prompt_tokens', 'ms', 'ms_per_token',
                    'tokens_per_s', 'stop_reason', 'batch_size', 'ttft_ms'):
            assert key in done
        for key in ('text', 'token_ids', 'prompt_tokens', 'stop_reason'):
            assert done[key] == d[key]
        assert done['ttft_ms'] >= 0 and done['ms'] > 0
        # the request really went through the scheduler with same args
        assert sched.calls[-1]['kw']['policy'] == 'refill'


def test_stream_add_bos_false():
    sched = FakeScheduler()
    with running_batched(sched, max_wait_ms=10) as (_, host, port, _):
        st, _, events = stream_request(host, port,
                                       {'prompt': 'hello', 'max_new_tokens': 3,
                                        'add_bos': False, 'stream': True})
        assert st == 200
        exp, ntok = expected_ids('hello', 3, add_bos=False)
        assert [t['token_id'] for t in tokens_of(events)] == exp
        done = done_of(events)
        assert done['token_ids'] == exp and done['prompt_tokens'] == ntok


def test_stream_tokens_arrive_incrementally_and_interleaved():
    sched = FakeScheduler(token_delay=0.12)
    with running_batched(sched, threads=2, batch_size=8, max_wait_ms=200,
                         max_new_tokens_limit=16) as (_, host, port, _):
        barrier = threading.Barrier(2)
        out = [None, None]
        prompts = ['alpha', 'beta gamma']
        G = 4

        def call(i):
            barrier.wait(10)
            out[i] = stream_request(host, port, {'prompt': prompts[i],
                                                 'max_new_tokens': G,
                                                 'stream': True})

        ths = [threading.Thread(target=call, args=(i,)) for i in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        assert len(sched.calls) == 1 and len(sched.calls[0]['Gs']) == 2
        for i in range(2):
            st, _, events = out[i]
            assert st == 200
            toks = tokens_of(events)
            assert len(toks) == G and [t['index'] for t in toks] == list(range(G))
            exp_ids, _ = expected_ids(prompts[i], G)
            assert [t['token_id'] for t in toks] == exp_ids
            times = [t for _, _, t in events]
            assert all(times[k] <= times[k + 1] + 1e-6 for k in range(len(times) - 1))
            first_tok = next(ev_t for ev, d, ev_t in events if ev == 'token')
            done_t = next(ev_t for ev, d, ev_t in events if ev == 'done')
            # first token arrives long before the last one / done
            assert done_t - first_tok > 0.3, (done_t - first_tok)
            assert times[-1] - times[0] > 0.3


def test_stream_errors_before_start_are_json():
    sched = FakeScheduler()
    with running_batched(sched, max_wait_ms=10) as (_, host, port, base):
        st, ctype, d = stream_request(host, port,
                                      {'prompt': 'x' * 200, 'max_new_tokens': 2,
                                       'stream': True})
        assert st == 400 and 'application/json' in ctype and 'max_S=192' in d['error']
        st, ctype, d = stream_request(host, port,
                                      {'prompt': '', 'max_new_tokens': 2, 'stream': True})
        assert st == 400 and 'application/json' in ctype and 'error' in d
        st, ctype, d = stream_request(host, port,
                                      {'prompt': 'x', 'max_new_tokens': 2, 'stream': 'no'})
        assert st == 400 and 'application/json' in ctype
        assert len(sched.calls) == 0


def test_stream_queue_overflow_returns_503_json():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_queue=1) as (_, host, port, _):
        out1, out2 = [None], [None]
        t1 = threading.Thread(target=_stream_collect,
                              args=(host, port, {'prompt': 'first', 'max_new_tokens': 2,
                                                 'stream': True}, out1))
        t1.start()
        assert sched.started.wait(5)
        t2 = threading.Thread(target=_stream_collect,
                              args=(host, port, {'prompt': 'second', 'max_new_tokens': 2,
                                                 'stream': True}, out2))
        t2.start()
        assert bs_wait(lambda: json.loads(http_req(
            'http://%s:%d' % (host, port), 'GET', '/health')[2])['queue'] == 1)
        st, ctype, d = stream_request(host, port, {'prompt': 'third',
                                                   'max_new_tokens': 2, 'stream': True})
        assert st == 503 and 'application/json' in ctype and 'queue is full' in d['error']
        sched.gate.set()
        t1.join(10)
        t2.join(10)
        assert out1[0][0] == 200 and out2[0][0] == 200
        assert done_of(out1[0][2])['batch_size'] == 1
        assert done_of(out2[0][2])['batch_size'] == 1


def bs_wait(pred, timeout=5.0, step=0.005):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(step)
    return pred()


def test_stream_scheduler_error_event_and_survives():
    sched = FakeScheduler(fail_times=1)
    with running_batched(sched, max_wait_ms=10) as (_, host, port, _):
        st, ctype, events = stream_request(host, port,
                                           {'prompt': 'boom', 'max_new_tokens': 3,
                                            'stream': True})
        assert st == 200 and 'text/event-stream' in ctype
        errs = errors_of(events)
        assert len(errs) == 1 and 'scheduler boom' in errs[0]['error']
        assert not [e for e in events if e[0] == 'done']
        # worker survives, next stream works
        st, _, events = stream_request(host, port, {'prompt': 'ok', 'max_new_tokens': 2,
                                                    'stream': True})
        assert st == 200 and not errors_of(events)
        assert [t['token_id'] for t in tokens_of(events)] == expected_ids('ok', 2)[0]


def test_stream_client_disconnect_does_not_break_others():
    sched = FakeScheduler(token_delay=0.08)
    with running_batched(sched, threads=2, batch_size=8, max_wait_ms=300,
                         max_new_tokens_limit=16) as (_, host, port, _):
        # client A opens a stream socket, reads the first token event, then drops
        body = json.dumps({'prompt': 'drop me', 'max_new_tokens': 5, 'stream': True})
        body = body.encode('utf-8')
        s = socket.create_connection((host, port), timeout=10)
        s.sendall(b'POST /generate HTTP/1.1\r\nHost: localhost\r\n'
                  b'Content-Type: application/json\r\n'
                  b'Content-Length: %d\r\n\r\n' % len(body) + body)
        s.settimeout(15)
        buf = b''
        while b'event: token' not in buf:
            chunk = s.recv(4096)
            assert chunk, 'connection closed before first token'
            buf += chunk
        s.close()
        out = [None, None]
        ths = []
        for i, p in enumerate(['keep one', 'keep two']):
            t = threading.Thread(target=_stream_collect,
                                 args=(host, port, {'prompt': p, 'max_new_tokens': 5,
                                                    'stream': True}, out, i))
            t.start()
            ths.append(t)
        for t in ths:
            t.join(30)
        for i, p in enumerate(['keep one', 'keep two']):
            st, _, events = out[i]
            assert st == 200 and not errors_of(events)
            assert [t['token_id'] for t in tokens_of(events)] == expected_ids(p, 5)[0]
            assert done_of(events)['token_ids'] == expected_ids(p, 5)[0]
        # non-stream and stream both still work afterwards
        st, _, d = post_json('http://%s:%d' % (host, port),
                             {'prompt': 'after', 'max_new_tokens': 3})
        assert st == 200 and d['token_ids'] == expected_ids('after', 3)[0]
        st, _, events = stream_request(host, port, {'prompt': 'after2',
                                                    'max_new_tokens': 3, 'stream': True})
        assert st == 200 and not errors_of(events)


def test_stream_slow_client_queue_overflow_is_reported():
    class BigTok(FakeTokenizer):
        def decode(self, ids, skip_special_tokens=True):
            return 'x' * (256 * 1024) * len(ids)

    sched = FakeScheduler()
    with running_batched(sched, tokenizer=BigTok(), max_wait_ms=10,
                         stream_queue_size=1, max_new_tokens_limit=16) as (httpd, host, port, _):
        conn = http.client.HTTPConnection(host, port, timeout=30)
        body = json.dumps({'prompt': 'slow', 'max_new_tokens': 5, 'stream': True}).encode()
        conn.request('POST', '/generate', body=body,
                     headers={'Content-Type': 'application/json'})
        resp = conn.getresponse()
        assert resp.status == 200
        time.sleep(0.5)  # do not read: handler blocks on write, worker overflows queue
        raw = resp.read().decode('utf-8')
        conn.close()
        events = []
        for block in raw.split('\n\n'):
            if not block.strip():
                continue
            ev, data = None, None
            for line in block.splitlines():
                if line.startswith('event: '):
                    ev = line[len('event: '):]
                elif line.startswith('data: '):
                    data = json.loads(line[len('data: '):])
            events.append((ev, data))
        assert any(ev == 'error' and 'overflow' in d['error'] for ev, d in events), \
            [ev for ev, _ in events]
        assert not any(ev == 'done' for ev, _ in events)
        # server still healthy and serves the next request (with a normal queue size)
        httpd.app.stream_queue_size = 1024
        st, _, events = stream_request(host, port, {'prompt': 'next', 'max_new_tokens': 2,
                                                    'stream': True})
        assert st == 200 and not errors_of(events)


def test_stream_disconnect_while_queued_never_reaches_scheduler():
    sched = FakeScheduler(block=True)
    with running_batched(sched, threads=2, batch_size=1, max_wait_ms=10,
                         max_queue=4) as (httpd, host, port, base):
        out1 = []
        t1 = threading.Thread(target=lambda: out1.append(
            post_json(base, {'prompt': 'first', 'max_new_tokens': 2})))
        t1.start()
        assert sched.started.wait(5)
        body = json.dumps({'prompt': 'drop queued', 'max_new_tokens': 2,
                           'stream': True}).encode('utf-8')
        s = socket.create_connection((host, port), timeout=5)
        s.sendall(b'POST /generate HTTP/1.1\r\nHost: localhost\r\n'
                  b'Content-Type: application/json\r\n'
                  b'Content-Length: %d\r\n\r\n' % len(body) + body)
        try:
            s.recv(1024)
        except OSError:
            pass
        s.close()
        assert wait_until(lambda: bool(httpd.app._pending) and
                          httpd.app._pending[0].cancelled, timeout=5)
        sched.gate.set()
        t1.join(10)
        assert out1 and out1[0][0] == 200
        assert wait_until(lambda: len(httpd.app._pending) == 0, timeout=5)
        time.sleep(0.1)
        assert len(sched.calls) == 1
        dropped = [10 + (ord(c) % 90) for c in 'drop queued']
        assert all(p not in sched.calls[0]['prompts'] for p in
                   (dropped, [bs.BOS_ID] + dropped))
        st, _, d = post_json(base, {'prompt': 'after', 'max_new_tokens': 2})
        assert st == 200 and d['token_ids'] == expected_ids('after', 2)[0]
        assert len(sched.calls) == 2
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200


def test_stream_nonstream_requests_mix():
    sched = FakeScheduler(token_delay=0.05)
    with running_batched(sched, threads=2, batch_size=8, max_wait_ms=200,
                         max_new_tokens_limit=16) as (_, host, port, base):
        barrier = threading.Barrier(2)
        out = [None, None]

        def nonstream():
            barrier.wait(10)
            out[0] = ('json', post_json(base, {'prompt': 'plain', 'max_new_tokens': 3}))

        def stream():
            barrier.wait(10)
            out[1] = ('sse', stream_request(host, port,
                                            {'prompt': 'flow', 'max_new_tokens': 3,
                                             'stream': True}))

        ths = [threading.Thread(target=nonstream), threading.Thread(target=stream)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
        assert len(sched.calls) == 1 and len(sched.calls[0]['Gs']) == 2
        st, _, d = out[0][1]
        assert st == 200 and d['token_ids'] == expected_ids('plain', 3)[0]
        assert d['batch_size'] == 2
        st, _, events = out[1][1]
        assert st == 200 and not errors_of(events)
        assert [t['token_id'] for t in tokens_of(events)] == expected_ids('flow', 3)[0]
        assert done_of(events)['batch_size'] == 2


# --------------------------------------------------------------------------- real model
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
    'Once upon a time there was a small robot that',
    '2 + 2 =',
    'In the beginning God created the heaven and the earth.',
]


def _run_parallel_streams(host, port, cases, timeout=180):
    """cases: list of (prompt, G). Returns list of (status, events, first_evt_time)."""
    barrier = threading.Barrier(len(cases))
    out = [None] * len(cases)

    def call(i, prompt, g):
        barrier.wait(30)
        st, ctype, events = stream_request(host, port, {'prompt': prompt,
                                                        'max_new_tokens': g,
                                                        'stream': True},
                                           timeout=timeout)
        out[i] = (st, ctype, events)

    ths = [threading.Thread(target=call, args=(i, p, g))
           for i, (p, g) in enumerate(cases)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout + 30)
    return out


def test_real_stream_matches_runtime_and_nonstream(real_env):
    rt, _, _, host, port, base = real_env
    G = 6
    prompts = REAL_PROMPTS
    expected = [rt.generate(p, max_new_tokens=G, threads=6, add_bos=True)
                for p in prompts]
    # non-stream batched baseline for one prompt
    st, _, non = post_json(base, {'prompt': prompts[0], 'max_new_tokens': G})
    assert st == 200 and non['token_ids'] == expected[0].token_ids
    out = _run_parallel_streams(host, port, [(p, G) for p in prompts])
    sizes = []
    for i, (st, ctype, events) in enumerate(out):
        assert st == 200 and 'text/event-stream' in ctype
        assert not errors_of(events), events
        toks = tokens_of(events)
        assert [t['index'] for t in toks] == list(range(len(toks)))
        ids = [t['token_id'] for t in toks]
        assert ids == expected[i].token_ids, (i, ids, expected[i].token_ids)
        done = done_of(events)
        assert done['token_ids'] == expected[i].token_ids
        assert done['text'] == expected[i].text
        assert done['prompt_tokens'] == expected[i].prompt_tokens
        assert done['stop_reason'] == expected[i].stop_reason
        assert ''.join(t['text'] for t in toks) == done['text']
        assert done['ms'] > 0 and done['ttft_ms'] >= 0
        sizes.append(done['batch_size'])
    assert max(sizes) >= 2, 'expected concurrent stream requests to be batched: %r' % sizes
    # mixed: non-stream still works on the same server
    st, _, d = post_json(base, {'prompt': prompts[1], 'max_new_tokens': G})
    assert st == 200 and d['token_ids'] == expected[1].token_ids


def test_real_stream_is_incremental(real_env):
    _, _, _, host, port, _ = real_env
    G = 12
    prompts = REAL_PROMPTS
    out = _run_parallel_streams(host, port, [(p, G) for p in prompts])
    all_first = []
    all_done = []
    for i, (st, _, events) in enumerate(out):
        assert st == 200 and not errors_of(events)
        toks = [(d, t) for ev, d, t in events if ev == 'token']
        assert [d['index'] for d, _ in toks] == list(range(len(toks)))
        assert [t for _, t in toks] == sorted(t for _, t in toks)
        first_t = toks[0][1]
        done_t = done_of_time(events)
        assert done_t - first_t > 0.2, (i, done_t - first_t)
        # tokens did not all arrive in one burst at the end
        assert toks[-1][1] - first_t > 0.2, (i, toks[-1][1] - first_t)
        all_first.append(first_t)
        all_done.append(done_t)
    # at least one request saw its first token well before the slowest batch finished
    assert min(all_first) < max(all_done) - 0.2


def done_of_time(events):
    return next(t for ev, d, t in events if ev == 'done')


def test_real_stream_disconnect_does_not_break_others(real_env):
    rt, _, _, host, port, base = real_env
    G = 8
    expected = [rt.generate(p, max_new_tokens=G, threads=6, add_bos=True).token_ids
                for p in REAL_PROMPTS[:3]]
    # raw client that disconnects right after the first token event
    body = json.dumps({'prompt': REAL_PROMPTS[2], 'max_new_tokens': G,
                       'stream': True}).encode('utf-8')
    s = socket.create_connection((host, port), timeout=10)
    s.sendall(b'POST /generate HTTP/1.1\r\nHost: localhost\r\n'
              b'Content-Type: application/json\r\n'
              b'Content-Length: %d\r\n\r\n' % len(body) + body)
    s.settimeout(60)
    out = [None, None, None]

    def call(i, prompt):
        out[i] = stream_request(host, port, {'prompt': prompt, 'max_new_tokens': G,
                                            'stream': True}, timeout=120)

    ths = [threading.Thread(target=call, args=(i, REAL_PROMPTS[i])) for i in range(3)]
    for t in ths:
        t.start()
    buf = b''
    while b'event: token' not in buf:
        chunk = s.recv(4096)
        assert chunk, 'connection closed before first token'
        buf += chunk
    s.close()
    for t in ths:
        t.join(150)
    for i in range(3):
        st, _, events = out[i]
        assert st == 200 and not errors_of(events)
        assert [t['token_id'] for t in tokens_of(events)] == expected[i]
        assert done_of(events)['token_ids'] == expected[i]
    # server still fine afterwards
    st, _, events = stream_request(host, port, {'prompt': REAL_PROMPTS[0],
                                               'max_new_tokens': 4, 'stream': True})
    assert st == 200 and not errors_of(events)
    exp4 = rt.generate(REAL_PROMPTS[0], max_new_tokens=4, threads=6, add_bos=True)
    st, _, d = post_json(base, {'prompt': REAL_PROMPTS[0], 'max_new_tokens': 4})
    assert st == 200 and d['token_ids'] == exp4.token_ids
