"""Batched HTTP server for lut-bitnet (stdlib only).

ThreadingHTTPServer handlers validate requests and enqueue them; one worker thread
collects up to --batch-size requests (or waits --max-wait-ms) and runs
service.run_schedule_svc(policy="refill", chunk_size=0, admit_order="longest") on one
SvcEngine (KV slot pool + optional PrefixKVCache). Non-stream handlers block on an
Event and return one JSON response after the batch is done; stream handlers read a
per-request bounded event queue fed by service.run_schedule_svc(on_token=...) and
write SSE as tokens are generated (worker never blocks on a slow client).

Endpoints:
  GET  /health   -> {"status":"ok","batched":true,"queue":N,"busy_batch":N,
                     "threads":6,"model":"bitnet-2b4t","version":...}
  POST /generate -> JSON body {"prompt": str, "max_new_tokens": int = 32,
                               "add_bos": bool = true, "stream": bool = false}
       stream=false: JSON {text, token_ids, prompt_tokens, ms, ms_per_token,
                           tokens_per_s, stop_reason, batch_size, ttft_ms}
       stream=true : SSE (text/event-stream), events: token, done, error;
                     token data {index, token_id, text}; done data = same JSON as stream=false

Greedy only; one model/process; optional API key; no TLS. Queue overflow or
--queue-timeout-ms expiry -> 503. POST /generate checks Content-Type, Host, Origin and
API key before reading the body (like server/http_server.py).
Run: python server/batched_server.py --host 127.0.0.1 --port 8000 --threads 6 \
       --batch-size 8 --max-wait-ms 40 [--model-dir ...] [--kv-dtype fp32|bf16]
"""
import argparse
import os
import queue
import select
import socket
import sys
import threading
import time
from collections import deque

if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import __version__ as SERVER_VERSION  # noqa: E402
from server import http_server as hs  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_NAME = hs.MODEL_NAME
BOS_ID = 128000
EOS_ID = 128001


def log(*a):
    print('[batched]', *a, file=sys.stderr, flush=True)


class QueueFull(Exception):
    pass


class RequestFailed(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = int(status)


class _Request:
    __slots__ = ('ids', 'max_new_tokens', 'arrival', 'event', 'result', 'error', 'status',
                 'stream', 'q', 'cancelled', 'overflow', 'n_tok', 'first_tok_time',
                 'gen_so_far', 'decoded', 'in_batch')

    def __init__(self, ids, max_new_tokens, stream=False, queue_size=0):
        self.ids = ids
        self.max_new_tokens = int(max_new_tokens)
        self.arrival = time.perf_counter()
        self.event = threading.Event()
        self.result = None
        self.error = None
        self.status = 200
        self.stream = bool(stream)
        self.q = queue.Queue(maxsize=max(1, int(queue_size))) if stream else None
        self.cancelled = False
        self.overflow = False
        self.n_tok = 0
        self.first_tok_time = None
        self.gen_so_far = []
        self.decoded = ''
        self.in_batch = False


class BatchedApp:
    def __init__(self, engine, tokenizer, threads=6, batch_size=8, max_wait_ms=40,
                 max_new_tokens_limit=256, max_queue=64, kv_dtype='fp32',
                 policy='refill', admit_order='longest', cache=None, schedule_fn=None,
                 version=SERVER_VERSION, eos_id=EOS_ID, bos_id=BOS_ID, stream_queue_size=1024,
                 queue_timeout_ms=0.0, api_key=None, allowed_hosts=None, max_connections=64):
        self.engine = engine
        self.tokenizer = tokenizer
        self.threads = int(threads)
        self.batch_size = int(batch_size)
        self.max_wait_ms = float(max_wait_ms)
        self.max_new_tokens_limit = int(max_new_tokens_limit)
        self.max_queue = int(max_queue)
        self.kv_dtype = kv_dtype
        self.policy = policy
        self.admit_order = admit_order
        self.cache = cache
        self.schedule_fn = schedule_fn
        self.version = version
        self.eos_id = int(eos_id)
        self.bos_id = int(bos_id)
        self.stream_queue_size = int(stream_queue_size)
        if float(queue_timeout_ms) < 0:
            raise ValueError('queue_timeout_ms must be >= 0')
        self.queue_timeout_ms = float(queue_timeout_ms)
        self.api_key = api_key or None
        self.allowed_hosts = {str(h).lower()
                              for h in (allowed_hosts or hs.DEFAULT_ALLOWED_HOSTS)}
        self.max_connections = max(1, int(max_connections))
        self.max_S = int(getattr(engine, 'max_S', 192))
        self.cap = int(getattr(engine, 'cap', 224))
        self.max_slots = int(getattr(engine, 'max_slots', 8))
        if not (1 <= self.batch_size <= 8 and self.batch_size <= self.max_slots):
            raise ValueError('batch_size must be in 1..%d' % min(8, self.max_slots))
        self._tok_lock = threading.Lock()
        self._cond = threading.Condition()
        self._pending = deque()
        self._stopping = False
        self._busy = 0
        self._worker = None

    # ---- worker lifecycle -------------------------------------------------
    def start(self):
        if self._worker is not None:
            return
        self._worker = threading.Thread(target=self._worker_loop, name='batched-worker',
                                        daemon=True)
        self._worker.start()

    def stop(self, timeout=300.0):
        with self._cond:
            self._stopping = True
            pending = list(self._pending)
            self._pending.clear()
            self._cond.notify_all()
        for req in pending:
            self._fail(req, 503, 'server shutting down')
        w = self._worker
        if w is not None:
            w.join(timeout)

    def health(self):
        with self._cond:
            return {'queue': len(self._pending), 'busy_batch': self._busy}

    # ---- request side -----------------------------------------------------
    def encode_prompt(self, prompt, add_bos, max_new_tokens):
        with self._tok_lock:
            ids = [int(x) for x in self.tokenizer.encode(prompt, add_special_tokens=False).ids]
        if add_bos:
            ids = [self.bos_id] + ids
        if not ids:
            raise hs.ValidationError('prompt produced an empty token sequence')
        if len(ids) > self.max_S:
            raise hs.ValidationError('prompt has %d tokens (with BOS if add_bos), '
                                     'max_S=%d' % (len(ids), self.max_S))
        if len(ids) + int(max_new_tokens) + 1 > self.cap:
            raise hs.ValidationError(
                'prompt (%d tokens) + max_new_tokens (%d) + 1 exceeds engine cap %d; '
                'use max_new_tokens <= %d'
                % (len(ids), int(max_new_tokens), self.cap,
                   max(0, self.cap - len(ids) - 1)))
        return ids

    def _enqueue(self, req):
        with self._cond:
            if self._stopping:
                raise RequestFailed(503, 'server shutting down')
            if len(self._pending) >= self.max_queue:
                raise QueueFull('queue is full (max %d pending requests)' % self.max_queue)
            self._pending.append(req)
            self._cond.notify_all()

    def submit(self, ids, max_new_tokens):
        req = _Request(ids, max_new_tokens)
        self._enqueue(req)
        timeout = self.queue_timeout_ms / 1000.0 if self.queue_timeout_ms > 0 else None
        if timeout is None:
            req.event.wait()
        else:
            deadline = time.monotonic() + timeout
            while True:
                with self._cond:
                    if req.event.is_set():
                        break
                    wait_s = None
                    if not req.in_batch:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            removed = False
                            try:
                                self._pending.remove(req)
                                removed = True
                            except ValueError:
                                pass  # stop() took it; its handler will set the event
                            if removed:
                                req.cancelled = True
                                raise RequestFailed(503, 'queue wait timeout exceeded')
                            wait_s = 0.05
                        else:
                            wait_s = rem
                if req.event.wait(wait_s):
                    break
        if req.error is not None:
            raise RequestFailed(req.status, req.error)
        return req.result

    def submit_stream(self, ids, max_new_tokens):
        """Enqueue a streaming request; returns _Request whose q yields ('token', data)
        and finally ('done', result). Handler must drain q; worker never blocks on it."""
        req = _Request(ids, max_new_tokens, stream=True, queue_size=self.stream_queue_size)
        self._enqueue(req)
        return req

    # ---- worker side ------------------------------------------------------
    def _fail(self, req, status, message):
        if not req.event.is_set():
            req.status = int(status)
            req.error = message
            req.event.set()

    def _fail_batch(self, batch, status, message):
        for req in batch:
            self._fail(req, status, message)

    def _collect_batch(self):
        with self._cond:
            while True:
                while not self._pending and not self._stopping:
                    self._cond.wait()
                if self._stopping and not self._pending:
                    return None
                deadline = time.monotonic() + self.max_wait_ms / 1000.0
                batch = []
                while True:
                    while self._pending and len(batch) < self.batch_size:
                        req = self._pending.popleft()
                        if req.cancelled:
                            self._fail(req, 503, 'request cancelled')
                            continue
                        req.in_batch = True
                        batch.append(req)
                    if len(batch) >= self.batch_size or self._stopping:
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(rem)
                if batch:
                    self._busy = len(batch)
                    return batch
                if self._stopping:
                    return None
                # Only cancelled requests were queued: wait for fresh ones, never return None.

    def _get_schedule_fn(self):
        if self.schedule_fn is None:
            service_dir = os.path.join(ROOT, 'service')
            if service_dir not in sys.path:
                sys.path.insert(0, service_dir)
            import service as sv
            self.schedule_fn = sv.run_schedule_svc
        return self.schedule_fn

    def _push(self, req, kind, data):
        if req.cancelled or req.overflow:
            return
        try:
            req.q.put_nowait((kind, data))
        except queue.Full:
            req.overflow = True

    def _process_batch(self, batch):
        fn = self._get_schedule_fn()
        prompts = [r.ids for r in batch]
        Gs = [r.max_new_tokens for r in batch]
        stream_reqs = {i: r for i, r in enumerate(batch) if r.stream}

        def on_token(idx, tok, info=None):
            try:
                req = stream_reqs.get(int(idx))
            except (TypeError, ValueError):
                return
            if req is None or req.cancelled or req.overflow:
                return
            if req.first_tok_time is None:
                req.first_tok_time = time.perf_counter()
            tok = int(tok)
            req.gen_so_far.append(tok)
            try:
                with self._tok_lock:
                    full = self.tokenizer.decode(req.gen_so_far, skip_special_tokens=True)
            except Exception:
                full = req.decoded
            piece = full[len(req.decoded):]
            req.decoded = full
            data = {'index': req.n_tok, 'token_id': tok, 'text': piece}
            req.n_tok += 1
            self._push(req, 'token', data)

        t0 = time.perf_counter()
        try:
            res = fn(self.engine, prompts, Gs, policy=self.policy,
                     batch_cap=self.batch_size, chunk_size=0, nthreads=self.threads,
                     cache=self.cache, eos=self.eos_id, admit_order=self.admit_order,
                     on_token=on_token)
        except Exception as e:
            msg = '%s: %s' % (type(e).__name__, e)
            log('batch of %d failed: %s' % (len(batch), msg))
            self._fail_batch(batch, 500, msg)
            return
        t_end = time.perf_counter()
        rows = {int(row['idx']): row for row in res.get('requests', [])}
        n = len(batch)
        gens = []
        for i, req in enumerate(batch):
            row = rows.get(i)
            if row is None:
                self._fail(req, 500, 'missing scheduler result')
                gens.append(0)
                continue
            try:
                gen = [int(t) for t in row['gen']]
                with self._tok_lock:
                    text = self.tokenizer.decode(gen, skip_special_tokens=True)
            except Exception as e:
                self._fail(req, 500, '%s: %s' % (type(e).__name__, e))
                gens.append(0)
                continue
            ms = max(0.0, (t_end - req.arrival) * 1000.0)
            nt = len(gen)
            ttft_ms = (t0 - req.arrival) * 1000.0 + float(row.get('ttft_ms', 0.0))
            if req.stream and req.first_tok_time is not None:
                ttft_ms = (req.first_tok_time - req.arrival) * 1000.0
            result = {
                'text': text,
                'token_ids': gen,
                'prompt_tokens': int(row.get('prompt_tokens', len(req.ids))),
                'ms': round(ms, 3),
                'ms_per_token': round(ms / nt, 3) if nt else 0.0,
                'tokens_per_s': round(nt / (ms / 1000.0), 3) if nt and ms > 0 else 0.0,
                'stop_reason': 'eos' if gen and gen[-1] == self.eos_id else 'length',
                'batch_size': n,
                'ttft_ms': round(ttft_ms, 3),
            }
            req.result = result
            gens.append(nt)
            if req.stream:
                self._push(req, 'done', result)
                req.event.set()
            else:
                req.event.set()
        log('batch B=%d gen_tokens=%s wall=%.0fms' %
            (n, gens, (t_end - t0) * 1000.0))

    def _worker_loop(self):
        try:
            while True:
                batch = self._collect_batch()
                if batch is None:
                    break
                try:
                    self._process_batch(batch)
                except Exception as e:
                    msg = '%s: %s' % (type(e).__name__, e)
                    log('worker batch error: %s' % msg)
                    self._fail_batch(batch, 500, msg)
                finally:
                    with self._cond:
                        self._busy = 0
        finally:
            with self._cond:
                self._busy = 0
                pending = list(self._pending)
                self._pending.clear()
                self._stopping = True
            for req in pending:
                self._fail(req, 503, 'worker stopped')


class BatchedHTTPServer(hs.BoundedThreadingHTTPServer):
    request_queue_size = 64  # accept bursts of concurrent requests without SYN drops

    def __init__(self, addr, app):
        self.app = app
        super().__init__(addr, Handler, max_connections=app.max_connections)

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def server_close(self):
        self.app.stop()
        super().server_close()


class Handler(hs.Handler):
    def log_message(self, fmt, *args):
        sys.stderr.write('[batched] %s - %s\n' % (self.address_string(), fmt % args))
        sys.stderr.flush()

    def _health(self):
        app = self.server.app
        payload = {'status': 'ok', 'batched': True, 'threads': app.threads,
                   'model': MODEL_NAME, 'version': app.version}
        payload.update(app.health())
        self._send_json(200, payload)
        return 200

    def _generate(self):
        app = self.server.app
        try:
            hs.check_post_headers(self.headers, api_key=getattr(app, 'api_key', None),
                                  allowed_hosts=getattr(app, 'allowed_hosts',
                                                        hs.DEFAULT_ALLOWED_HOSTS))
        except hs.HeaderError as e:
            self.close_connection = True
            self._send_json(e.status, {'error': str(e)}, {'Connection': 'close'})
            return e.status
        try:
            raw = self._read_body()
            params = hs.parse_generate_request(raw, app.max_new_tokens_limit)
        except hs.PayloadTooLarge as e:
            self.close_connection = True
            self._send_json(413, {'error': str(e)})
            return 413
        except hs.ValidationError as e:
            self.close_connection = True
            self._send_json(400, {'error': str(e)})
            return 400
        if params['stream']:
            return self._generate_stream(params)
        try:
            ids = app.encode_prompt(params['prompt'], params['add_bos'],
                                    params['max_new_tokens'])
        except hs.ValidationError as e:
            self._send_json(400, {'error': str(e)})
            return 400
        try:
            result = app.submit(ids, params['max_new_tokens'])
        except QueueFull as e:
            self._send_json(503, {'error': str(e)}, {'Retry-After': '1'})
            return 503
        except RequestFailed as e:
            self._send_json(e.status, {'error': str(e)})
            return e.status
        self._send_json(200, result)
        return 200

    def _client_gone(self):
        try:
            ready, _, _ = select.select([self.connection], [], [], 0.05)
            if not ready:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b''
        except (OSError, ValueError):
            return True

    def _generate_stream(self, params):
        app = self.server.app
        try:
            ids = app.encode_prompt(params['prompt'], params['add_bos'],
                                    params['max_new_tokens'])
        except hs.ValidationError as e:
            self._send_json(400, {'error': str(e)})
            return 400
        try:
            req = app.submit_stream(ids, params['max_new_tokens'])
        except QueueFull as e:
            self._send_json(503, {'error': str(e)}, {'Retry-After': '1'})
            return 503
        except RequestFailed as e:
            self._send_json(e.status, {'error': str(e)})
            return e.status
        try:
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.send_header('X-Accel-Buffering', 'no')
            self.end_headers()
            self.close_connection = True
            while True:
                try:
                    kind, data = req.q.get(timeout=0.05)
                except queue.Empty:
                    if self._client_gone():
                        self._note = 'client disconnected'
                        req.cancelled = True
                        break
                    if req.error is not None:
                        self._write_sse('error', {'error': req.error})
                        break
                    if req.overflow:
                        self._write_sse('error', {'error': 'stream event queue overflow '
                                                           '(client too slow)'})
                        break
                    continue
                if kind == 'token':
                    self._write_sse('token', data)
                elif kind == 'done':
                    self._write_sse('done', data)
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            self._note = 'client disconnected'
            self.close_connection = True
            req.cancelled = True  # worker keeps this batch; queued events are dropped
        return 200


def create_server(engine, tokenizer, host='127.0.0.1', port=8000, threads=6, batch_size=8,
                  max_wait_ms=40, max_new_tokens_limit=256, max_queue=64, cache=None,
                  schedule_fn=None, version=SERVER_VERSION, queue_timeout_ms=0.0,
                  api_key=None, allowed_hosts=None, max_connections=64, **app_kw):
    app = BatchedApp(engine, tokenizer, threads=threads, batch_size=batch_size,
                     max_wait_ms=max_wait_ms, max_new_tokens_limit=max_new_tokens_limit,
                     max_queue=max_queue, cache=cache, schedule_fn=schedule_fn,
                     version=version, queue_timeout_ms=queue_timeout_ms, api_key=api_key,
                     allowed_hosts=allowed_hosts, max_connections=max_connections,
                     **app_kw)
    httpd = BatchedHTTPServer((host, int(port)), app)
    app.start()
    return httpd


def load_backend(model_dir=None, threads=6, kv_dtype='fp32', cache_blocks=64, prefix_len=0):
    """Build SvcEngine + tokenizer + optional PrefixKVCache (lazy service imports)."""
    if model_dir:
        os.environ['LUT_BITNET_MODEL_DIR'] = os.path.abspath(model_dir)
    service_dir = os.path.join(ROOT, 'service')
    if service_dir not in sys.path:
        sys.path.insert(0, service_dir)
    import compat as r9
    import service as sv
    engine = sv.SvcEngine(kv_dtype=kv_dtype)
    tok = r9.get_tokenizer()
    cache = None
    if cache_blocks > 0:
        cache = sv.PrefixKVCache(bytes_per_block=engine.kv_bytes_per_block,
                                 capacity_blocks=int(cache_blocks))
        if prefix_len > 0:
            pref = sv.chat_prefix_ids(tok)[:int(prefix_len)]
            # add_bos=False requests start with pref; add_bos=True with [BOS] + pref[:-1]
            hit0 = sv.warm_prefix(engine, cache, pref, int(threads))
            hit1 = sv.warm_prefix(engine, cache, [BOS_ID] + pref[:-1], int(threads))
            log('warmed ChatML prefix %d tokens: %d/%d cache blocks (no-bos/bos)' %
                (len(pref), hit0, hit1))
    return engine, tok, cache


def build_parser():
    ap = argparse.ArgumentParser(description='lut-bitnet batched HTTP server (greedy)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-wait-ms', type=float, default=40.0)
    ap.add_argument('--model-dir', default=None,
                    help='model dir (default: LUT_BITNET_MODEL_DIR or models/_cache/bitnet-2b4t)')
    ap.add_argument('--kv-dtype', choices=('fp32', 'bf16'), default='fp32')
    ap.add_argument('--max-new-tokens-limit', type=int, default=256)
    ap.add_argument('--max-queue', type=int, default=64)
    ap.add_argument('--policy', choices=('refill', 'static', 'continuous', 'decode-priority'),
                    default='refill')
    ap.add_argument('--admit-order', choices=('longest', 'fifo'), default='longest')
    ap.add_argument('--cache-blocks', type=int, default=64,
                    help='PrefixKVCache capacity in 16-token blocks (0 disables cache)')
    ap.add_argument('--prefix-len', type=int, default=0,
                    help='warm ChatML prefix of N tokens at startup (0..48; 0 = off)')
    ap.add_argument('--queue-timeout-ms', type=float, default=0.0,
                    help='max wait in the queue before 503 (0 = disabled)')
    ap.add_argument('--api-key', default=os.environ.get('LUT_BITNET_API_KEY') or None,
                    help='require Bearer/X-API-Key auth on /generate (default: env LUT_BITNET_API_KEY)')
    ap.add_argument('--allow-host', default=None,
                    help='comma-separated allowed Host/Origin hostnames '
                         '(default: localhost,127.0.0.1,::1)')
    ap.add_argument('--max-connections', type=int, default=64,
                    help='max concurrent HTTP connections (excess gets 503 JSON)')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if not (1 <= args.batch_size <= 8):
        print('--batch-size must be in 1..8', file=sys.stderr)
        return 2
    if not (1 <= args.threads <= 16):
        print('--threads must be in 1..16', file=sys.stderr)
        return 2
    if args.max_wait_ms < 0 or args.max_new_tokens_limit < 1 or args.max_queue < 1:
        print('--max-wait-ms must be >= 0, --max-new-tokens-limit and --max-queue >= 1',
              file=sys.stderr)
        return 2
    if args.queue_timeout_ms < 0 or args.max_connections < 1:
        print('--queue-timeout-ms must be >= 0, --max-connections >= 1', file=sys.stderr)
        return 2
    if args.cache_blocks < 0 or not (0 <= args.prefix_len <= 48):
        print('--cache-blocks must be >= 0, --prefix-len in 0..48', file=sys.stderr)
        return 2
    if args.prefix_len > 0 and args.cache_blocks == 0:
        print('--prefix-len requires --cache-blocks > 0', file=sys.stderr)
        return 2
    try:
        engine, tok, cache = load_backend(args.model_dir, args.threads, args.kv_dtype,
                                          args.cache_blocks, args.prefix_len)
    except Exception as e:
        print('failed to load model: %s: %s' % (type(e).__name__, e), file=sys.stderr)
        return 1
    httpd = None
    try:
        httpd = create_server(engine, tok, args.host, args.port, threads=args.threads,
                              batch_size=args.batch_size, max_wait_ms=args.max_wait_ms,
                              max_new_tokens_limit=args.max_new_tokens_limit,
                              max_queue=args.max_queue, cache=cache, kv_dtype=args.kv_dtype,
                              policy=args.policy, admit_order=args.admit_order,
                              queue_timeout_ms=args.queue_timeout_ms,
                              api_key=args.api_key,
                              allowed_hosts=hs._parse_allowed_hosts(args.allow_host),
                              max_connections=args.max_connections)
        host, port = httpd.server_address[:2]
        print('lut-bitnet batched HTTP server v%s on http://%s:%s (threads=%d, '
              'batch_size=%d, max_wait_ms=%.0f, policy=%s, kv_dtype=%s, cache=%s)'
              % (SERVER_VERSION, host, port, args.threads, args.batch_size,
                 args.max_wait_ms, args.policy, args.kv_dtype,
                 ('%d blocks' % args.cache_blocks) if cache is not None else 'off'),
              file=sys.stderr, flush=True)
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('interrupted, shutting down', file=sys.stderr)
    finally:
        if httpd is not None:
            httpd.server_close()
        close = getattr(engine, 'close', None)
        if close is not None:
            close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
