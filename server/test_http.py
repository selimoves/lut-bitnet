"""HTTP server tests: fast unit tests with a mock Runtime, plus real-model tests (skipped
if weights/DLL are missing).

Run from repo root:  python -m pytest server/test_http.py -q
Real-model tests need LUT_BITNET_MODEL_DIR (or models/_cache/bitnet-2b4t) and build/bitnet_lut.dll.
"""
import contextlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server import http_server as hs  # noqa: E402


# --------------------------------------------------------------------------- helpers
class _Res:
    pass


class FakeRuntime:
    """Deterministic in-process Runtime stand-in (no model, no DLL)."""

    def __init__(self, tokens=(11, 22, 33), slow=0.0):
        self.tokens = list(tokens)
        self.slow = slow
        self.calls = []
        self._mu = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.closed = False

    def _events(self, prompt, max_new_tokens, add_bos):
        with self._mu:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append((prompt, max_new_tokens, add_bos))
            if self.slow:
                time.sleep(self.slow)
            toks = [self.tokens[i % len(self.tokens)] for i in range(max_new_tokens)]
            pieces = ['<%d>' % t for t in toks]
            for i, (tok, piece) in enumerate(zip(toks, pieces)):
                if i and self.slow:
                    time.sleep(self.slow)
                yield i, tok, piece
                if prompt == 'midboom' and i == 0:
                    raise RuntimeError('mid boom')
            res = _Res()
            res.text = ''.join(pieces)
            res.token_ids = toks
            res.prompt_tokens = len(prompt.split())
            res.ms = 12.5
            res.ms_per_token = 12.5 / len(toks)
            res.tokens_per_s = len(toks) / 0.0125
            res.stop_reason = 'length'
            return res
        finally:
            with self._mu:
                self.active -= 1

    def generate(self, prompt, max_new_tokens=32, *, stream=False, add_bos=True, **_):
        if prompt == 'boom':
            raise RuntimeError('boom')
        gen = self._events(prompt, max_new_tokens, add_bos)
        if stream:
            return gen
        while True:
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value

    def close(self):
        self.closed = True


@contextlib.contextmanager
def running_server(runtime, threads=6, limit=256, **kw):
    httpd = hs.create_server(runtime, '127.0.0.1', 0, threads=threads,
                             max_new_tokens_limit=limit, **kw)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    host, port = httpd.server_address[:2]
    try:
        yield httpd, host, port, 'http://%s:%d' % (host, port)
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(5)


def http_req(base, method, path, obj=None, raw=None, headers=None, timeout=30,
             content_type='application/json'):
    data = None
    hdrs = dict(headers or {})
    if raw is not None:
        data = raw
    elif obj is not None:
        data = json.dumps(obj).encode('utf-8')
    if data is not None and content_type is not None and not any(
            k.lower() == 'content-type' for k in hdrs):
        hdrs['Content-Type'] = content_type
    req = urllib.request.Request(base + path, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def post_json(base, body, **kw):
    status, headers, body = http_req(base, 'POST', '/generate', obj=body, **kw)
    return status, headers, json.loads(body.decode('utf-8')) if body else None


def parse_sse(text):
    events = []
    for block in text.split('\n\n'):
        if not block.strip():
            continue
        ev = {'event': None, 'data': None}
        for line in block.splitlines():
            if line.startswith('event: '):
                ev['event'] = line[len('event: '):]
            elif line.startswith('data: '):
                ev['data'] = json.loads(line[len('data: '):])
        events.append(ev)
    return events


# --------------------------------------------------------------------------- unit tests (mock)
def test_parse_generate_request_validation():
    # defaults (max_new_tokens default is 32 and must fit the limit)
    p = hs.parse_generate_request(b'{"prompt":"hi"}', 64)
    assert p == {'prompt': 'hi', 'max_new_tokens': 32, 'stream': False, 'add_bos': True}
    p = hs.parse_generate_request(b'{"prompt":"hi","max_new_tokens":7,"stream":true,"add_bos":false}', 16)
    assert p == {'prompt': 'hi', 'max_new_tokens': 7, 'stream': True, 'add_bos': False}

    bad = [
        b'not json', b'[]', b'{}', b'{"prompt":""}', b'{"prompt":"   "}', b'{"prompt":5}',
        b'{"prompt":"hi","max_new_tokens":0}', b'{"prompt":"hi","max_new_tokens":-3}',
        b'{"prompt":"hi","max_new_tokens":17}', b'{"prompt":"hi","max_new_tokens":1.5}',
        b'{"prompt":"hi","max_new_tokens":true}', b'{"prompt":"hi","max_new_tokens":"8"}',
        b'{"prompt":"hi","stream":"yes"}', b'{"prompt":"hi","add_bos":1}',
        b'\xff\xfe',
    ]
    for raw in bad:
        with pytest.raises(hs.ValidationError):
            hs.parse_generate_request(raw, 16)
    # default 32 exceeds limit 16 -> rejected
    with pytest.raises(hs.ValidationError):
        hs.parse_generate_request(b'{"prompt":"hi"}', 16)
    with pytest.raises(hs.PayloadTooLarge):
        hs.parse_generate_request(b'{"prompt":"hi"}', 64, max_body_bytes=4)


def test_health_and_nonstream_with_mock():
    fake = FakeRuntime()
    with running_server(fake, threads=3, limit=16) as (_, _, _, base):
        st, hdrs, body = http_req(base, 'GET', '/health')
        assert st == 200 and 'application/json' in hdrs['Content-Type']
        d = json.loads(body)
        assert d['status'] == 'ok' and d['model'] == 'bitnet-2b4t' and d['threads'] == 3
        assert 'version' in d

        st, hdrs, d = post_json(base, {'prompt': 'hello world', 'max_new_tokens': 3})
        assert st == 200
        assert d == {'text': '<11><22><33>', 'token_ids': [11, 22, 33], 'prompt_tokens': 2,
                     'ms': 12.5, 'ms_per_token': round(12.5 / 3, 3),
                     'tokens_per_s': round(3 / 0.0125, 3), 'stop_reason': 'length'}
        assert fake.calls == [('hello world', 3, True)]

        st, _, d = post_json(base, {'prompt': 'hi', 'max_new_tokens': 2, 'add_bos': False})
        assert st == 200 and d['token_ids'] == [11, 22]
        assert fake.calls[-1] == ('hi', 2, False)


def test_stream_sse_with_mock():
    fake = FakeRuntime()
    with running_server(fake, limit=16) as (_, _, _, base):
        st, hdrs, body = http_req(base, 'POST', '/generate',
                                  obj={'prompt': 'stream me', 'max_new_tokens': 3, 'stream': True})
        assert st == 200
        assert hdrs['Content-Type'].startswith('text/event-stream')
        events = parse_sse(body.decode('utf-8'))
        assert [e['event'] for e in events] == ['token', 'token', 'token', 'done']
        assert [e['data']['token_id'] for e in events[:3]] == [11, 22, 33]
        assert [e['data']['text'] for e in events[:3]] == ['<11>', '<22>', '<33>']
        assert [e['data']['index'] for e in events[:3]] == [0, 1, 2]
        done = events[-1]['data']
        assert done['text'] == '<11><22><33>' and done['token_ids'] == [11, 22, 33]
        assert done['stop_reason'] == 'length' and done['tokens_per_s'] > 0


def test_error_codes_with_mock():
    fake = FakeRuntime()
    with running_server(fake, limit=8) as (_, host, port, base):
        # 400: validation
        for body in ({}, {'prompt': ''}, {'prompt': '  '}, {'prompt': 'x', 'max_new_tokens': 0},
                     {'prompt': 'x', 'max_new_tokens': -1}, {'prompt': 'x', 'max_new_tokens': 9},
                     {'prompt': 'x', 'stream': 'true'}):
            st, _, d = post_json(base, body)
            assert st == 400 and 'error' in d, body
        st, _, d = post_json(base, None, raw=b'{bad json')
        assert st == 400 and 'error' in d
        # 400: Content-Type present, missing Content-Length
        c = http.client.HTTPConnection(host, port, timeout=10)
        c.putrequest('POST', '/generate')
        c.putheader('Content-Type', 'application/json')
        c.endheaders()
        r = c.getresponse()
        assert r.status == 400
        r.read()
        c.close()
        # 413: body over 1 MiB (Content-Length limit)
        st, _, d = post_json(base, {'prompt': 'x' * ((1 << 20) + 10)})
        assert st == 413 and 'error' in d
        # 404: unknown path
        st, _, _ = http_req(base, 'GET', '/nope')
        assert st == 404
        st, _, _ = http_req(base, 'POST', '/nope', obj={'prompt': 'x'})
        assert st == 404
        # 405: wrong method on known path
        st, hdrs, _ = http_req(base, 'GET', '/generate')
        assert st == 405 and 'POST' in hdrs.get('Allow', '')
        st, hdrs, _ = http_req(base, 'POST', '/health', obj={})
        assert st == 405 and 'GET' in hdrs.get('Allow', '')
        for method in ('PUT', 'DELETE', 'PATCH', 'OPTIONS'):
            st, _, _ = http_req(base, method, '/generate', obj={'prompt': 'x'})
            assert st == 405, method
        # 500: model error -> JSON
        st, _, d = post_json(base, {'prompt': 'boom', 'max_new_tokens': 2})
        assert st == 500 and 'boom' in d['error']
        # 500 before stream starts -> JSON, not SSE
        st, hdrs, d = post_json(base, {'prompt': 'boom', 'max_new_tokens': 2, 'stream': True})
        assert st == 500 and 'application/json' in hdrs['Content-Type'] and 'boom' in d['error']
        # error mid-stream -> SSE error event after token
        st, hdrs, body = http_req(base, 'POST', '/generate',
                                  obj={'prompt': 'midboom', 'max_new_tokens': 3, 'stream': True})
        assert st == 200 and hdrs['Content-Type'].startswith('text/event-stream')
        events = parse_sse(body.decode('utf-8'))
        assert events[0]['event'] == 'token'
        assert events[-1]['event'] == 'error' and 'mid boom' in events[-1]['data']['error']
        assert all(e['event'] != 'done' for e in events)
        # server still healthy afterwards
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200


def test_post_header_guards():
    fake = FakeRuntime()
    with running_server(fake, limit=16) as (_, host, port, base):
        body = {'prompt': 'hi', 'max_new_tokens': 2}
        # missing / wrong Content-Type -> 415 (body is never parsed)
        st, hdrs, d = post_json(base, body, content_type=None)
        assert st == 415 and 'error' in d and hdrs.get('Connection') == 'close'
        st, _, d = post_json(base, body, content_type='text/plain')
        assert st == 415 and 'error' in d
        st, _, _ = post_json(base, body, content_type='application/json; charset=utf-8')
        assert st == 200
        # evil Origin with loopback Host -> 403
        st, _, d = post_json(base, body, headers={'Origin': 'http://evil.example'})
        assert st == 403 and 'error' in d
        # evil Host + matching evil Origin -> 403 (DNS rebinding)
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
        # loopback Host + Origin -> 200
        st, _, d = post_json(base, body, headers={'Origin': 'http://127.0.0.1:%d' % port})
        assert st == 200 and d['token_ids'] == [11, 22]
        # mismatched Origin port -> 403
        st, _, _ = post_json(base, body, headers={'Origin': 'http://127.0.0.1:1'})
        assert st == 403
        # keep-alive after 415: connection was closed, fresh connection works
        c = http.client.HTTPConnection(host, port, timeout=5)
        c.request('POST', '/generate', body=raw, headers={'Content-Type': 'text/plain'})
        r = c.getresponse()
        assert r.status == 415
        r.read()
        c.close()
        st, _, _ = post_json(base, body)
        assert st == 200


def test_api_key_and_health_open():
    fake = FakeRuntime()
    with running_server(fake, limit=16, api_key='secret') as (_, host, port, base):
        body = {'prompt': 'hi', 'max_new_tokens': 2}
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200
        st, _, d = post_json(base, body)
        assert st == 401 and 'error' in d
        st, _, _ = post_json(base, body, headers={'Authorization': 'Bearer nope'})
        assert st == 401
        st, _, _ = post_json(base, body, headers={'X-API-Key': 'nope'})
        assert st == 401
        st, _, d = post_json(base, body, headers={'Authorization': 'Bearer secret'})
        assert st == 200 and d['token_ids'] == [11, 22]
        st, _, d = post_json(base, body, headers={'X-API-Key': 'secret'})
        assert st == 200 and d['token_ids'] == [11, 22]
        # 401 keeps the connection closed; a new connection works
        st, hdrs, _ = post_json(base, body, headers={'Authorization': 'Bearer nope'})
        assert st == 401 and hdrs.get('Connection') == 'close'
        st, _, _ = post_json(base, body, headers={'X-API-Key': 'secret'})
        assert st == 200


def test_max_connections_1_second_gets_503():
    fake = FakeRuntime(slow=0.3)
    with running_server(fake, limit=8, max_connections=1) as (_, _, _, base):
        result = []

        def slow_call():
            result.append(post_json(base, {'prompt': 'slow', 'max_new_tokens': 1}))

        t = threading.Thread(target=slow_call)
        t.start()
        deadline = time.time() + 5
        while fake.active == 0 and time.time() < deadline:
            time.sleep(0.005)
        assert fake.active == 1
        t0 = time.perf_counter()
        st, _, d = post_json(base, {'prompt': 'second', 'max_new_tokens': 1}, timeout=5)
        dt = time.perf_counter() - t0
        assert st == 503 and 'connections' in d['error'] and dt < 1.0
        t.join(10)
        assert result and result[0][0] == 200
        # semaphore released after the first connection finished
        st, _, _ = http_req(base, 'GET', '/health')
        assert st == 200


def test_serialized_generation_and_health_while_busy():
    fake = FakeRuntime(slow=0.25)
    with running_server(fake, limit=8) as (_, _, _, base):
        results = []

        def call(prompt):
            results.append(post_json(base, {'prompt': prompt, 'max_new_tokens': 1})[0])

        t1 = threading.Thread(target=call, args=('first',))
        t1.start()
        deadline = time.time() + 5
        while fake.active == 0 and time.time() < deadline:
            time.sleep(0.005)
        assert fake.active == 1
        t0 = time.perf_counter()
        st, _, body = http_req(base, 'GET', '/health')
        dt = time.perf_counter() - t0
        assert st == 200 and json.loads(body)['status'] == 'ok'
        assert dt < 0.2, 'health must not wait for the generation lock: %.3fs' % dt

        t2 = threading.Thread(target=call, args=('second',))
        t2.start()
        t1.join(10)
        t2.join(10)
        assert sorted(results) == [200, 200]
        assert fake.max_active == 1, 'generation requests must be serialized'


# --------------------------------------------------------------------------- real model tests
def _model_available():
    try:
        from lut_bitnet import find_dll
        from lut_bitnet._model import default_model_dir
        find_dll()
    except Exception:
        return False
    d = default_model_dir()
    return all(os.path.exists(os.path.join(d, p)) for p in
               ('model.safetensors', 'tokenizer.json', os.path.join('lut_codes', 'decode_full', 'L00_qkv.bin')))


@pytest.fixture(scope='module')
def real_server():
    if not _model_available():
        pytest.skip('BitNet model dir or build/bitnet_lut.dll not available')
    from lut_bitnet import Runtime
    rt = Runtime(threads=6)
    with running_server(rt, threads=6, limit=64) as srv:
        yield rt, srv[1], srv[2], srv[3]
    rt.close()


PROMPT = 'The capital of France is'


def test_real_health(real_server):
    _, _, _, base = real_server
    st, _, body = http_req(base, 'GET', '/health')
    d = json.loads(body)
    assert st == 200 and d['status'] == 'ok' and d['model'] == 'bitnet-2b4t'
    from lut_bitnet import __version__
    assert d['threads'] == 6 and d['version'] == __version__


def test_real_nonstream_matches_runtime(real_server):
    rt, _, _, base = real_server
    for add_bos in (True, False):
        expected = rt.generate(PROMPT, max_new_tokens=12, add_bos=add_bos)
        st, _, d = post_json(base, {'prompt': PROMPT, 'max_new_tokens': 12, 'add_bos': add_bos})
        assert st == 200
        assert d['token_ids'] == expected.token_ids
        assert d['text'] == expected.text
        assert d['prompt_tokens'] == expected.prompt_tokens
        assert d['stop_reason'] == expected.stop_reason
        assert d['ms'] > 0 and d['ms_per_token'] > 0 and d['tokens_per_s'] > 0
        ratio = d['ms_per_token'] / expected.ms_per_token
        assert 0.3 < ratio < 3.0  # timing jitter on a shared machine


def test_real_stream_matches_runtime(real_server):
    rt, _, _, base = real_server
    expected = rt.generate(PROMPT, max_new_tokens=12, add_bos=True)
    st, hdrs, body = http_req(base, 'POST', '/generate',
                              obj={'prompt': PROMPT, 'max_new_tokens': 12, 'stream': True})
    assert st == 200 and hdrs['Content-Type'].startswith('text/event-stream')
    events = parse_sse(body.decode('utf-8'))
    tokens = [e['data'] for e in events if e['event'] == 'token']
    done = [e['data'] for e in events if e['event'] == 'done']
    assert len(done) == 1 and events[-1]['event'] == 'done'
    assert [t['index'] for t in tokens] == list(range(len(tokens)))
    assert [t['token_id'] for t in tokens] == expected.token_ids
    assert ''.join(t['text'] for t in tokens) == expected.text
    assert done[0]['token_ids'] == expected.token_ids
    assert done[0]['text'] == expected.text
    assert done[0]['stop_reason'] == expected.stop_reason
    assert done[0]['prompt_tokens'] == expected.prompt_tokens


def test_real_client_disconnect_does_not_break_server(real_server):
    _, host, port, base = real_server
    for _ in range(2):
        c = http.client.HTTPConnection(host, port, timeout=10)
        payload = json.dumps({'prompt': PROMPT, 'max_new_tokens': 16, 'stream': True}).encode()
        c.request('POST', '/generate', body=payload, headers={'Content-Type': 'application/json'})
        r = c.getresponse()
        assert r.status == 200
        first = r.read(16)  # read a bit of the SSE stream, then hang up mid-generation
        assert first
        r.close()
        c.close()
    st, _, d = post_json(base, {'prompt': PROMPT, 'max_new_tokens': 3})
    assert st == 200 and len(d['token_ids']) == 3
    st, _, _ = http_req(base, 'GET', '/health')
    assert st == 200
