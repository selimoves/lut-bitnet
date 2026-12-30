"""Minimal single-worker HTTP server for lut-bitnet (stdlib only).

Endpoints:
  GET  /health   -> {"status":"ok","model":"bitnet-2b4t","threads":6,"version":"0.1.3"}
  POST /generate -> JSON body {"prompt": str, "max_new_tokens": int = 32,
                               "stream": bool = false, "add_bos": bool = true}
       stream=false: JSON stats + text/token_ids
       stream=true : SSE (text/event-stream), events: token, done, error

Single-worker: one Runtime is loaded once; /generate requests are serialized with a
threading.Lock (health does not take the lock and answers while generation is busy).
Greedy decoding only (no sampling/temperature); one model per process.
POST /generate requires Content-Type: application/json, a loopback Host (or --allow-host),
matching Origin if sent, and an API key if --api-key/LUT_BITNET_API_KEY is set.
No TLS; /health is open.

Run:  python server/http_server.py --host 127.0.0.1 --port 8000 --threads 6 [--model-dir ...]
"""
import argparse
import hmac
import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import __version__ as SERVER_VERSION  # noqa: E402

try:
    from lut_bitnet import __version__ as RUNTIME_VERSION  # noqa: E402
except Exception:  # pragma: no cover - lut_bitnet is present in this repo
    RUNTIME_VERSION = 'unknown'

MODEL_NAME = 'bitnet-2b4t'
MAX_BODY_BYTES = 1 << 20  # 1 MiB
ROUTES = {'/health': ('GET',), '/generate': ('POST',)}
DEFAULT_ALLOWED_HOSTS = frozenset({'localhost', '127.0.0.1', '::1'})


class ValidationError(ValueError):
    pass


class PayloadTooLarge(ValidationError):
    pass


class HeaderError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = int(status)


def _parse_authority(value):
    """'host[:port]' / '[v6]:port' -> (lowercase hostname, port) or (None, None)."""
    if not value:
        return None, None
    value = value.strip()
    if not value or any(ch in value for ch in '/?#@ \t\r\n'):
        return None, None
    try:
        parts = urlsplit('//' + value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return None, None
    return (host.lower() if host else None), port


def _parse_allowed_hosts(value):
    if not value:
        return set(DEFAULT_ALLOWED_HOSTS)
    hosts = {h.strip().lower() for h in value.split(',') if h.strip()}
    return hosts or set(DEFAULT_ALLOWED_HOSTS)


def check_post_headers(headers, api_key=None, allowed_hosts=DEFAULT_ALLOWED_HOSTS):
    """Validate POST /generate headers before reading the body. Raises HeaderError."""
    allowed = {str(h).lower() for h in (allowed_hosts or DEFAULT_ALLOWED_HOSTS)}
    ctype = headers.get('Content-Type') or ''
    if ctype.split(';', 1)[0].strip().lower() != 'application/json':
        raise HeaderError(415, 'Content-Type must be application/json')
    host_raw = (headers.get('Host') or '').strip()
    host_name, host_port = _parse_authority(host_raw)
    if host_name is None or host_name not in allowed:
        raise HeaderError(403, 'Host is not allowed')
    origin = headers.get('Origin')
    if origin:
        try:
            ou = urlsplit(origin.strip())
            oh = (ou.hostname or '').lower()
            op = ou.port
        except ValueError:
            raise HeaderError(403, 'Origin is not allowed')
        if op is None:
            op = 443 if ou.scheme == 'https' else 80 if ou.scheme == 'http' else None
        if not oh or oh not in allowed:
            raise HeaderError(403, 'Origin is not allowed')
        if (ou.netloc or '').lower() != host_raw.lower() and not (
                op is not None and host_port is not None and op == host_port):
            raise HeaderError(403, 'Origin does not match Host')
    if api_key:
        key = str(api_key).encode('utf-8')
        auth = headers.get('Authorization') or ''
        bearer = auth[7:] if auth[:7].lower() == 'bearer ' else ''
        xkey = headers.get('X-API-Key') or ''
        if not any(c and hmac.compare_digest(c.encode('utf-8'), key)
                   for c in (bearer, xkey)):
            raise HeaderError(401, 'API key required')
    return None


def parse_generate_request(raw, max_new_tokens_limit, max_body_bytes=MAX_BODY_BYTES):
    """Validate raw POST body -> normalized dict. Raises ValidationError/PayloadTooLarge."""
    if len(raw) > max_body_bytes:
        raise PayloadTooLarge(f'body exceeds {max_body_bytes} bytes')
    try:
        data = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValidationError(f'invalid JSON: {e}')
    if not isinstance(data, dict):
        raise ValidationError('JSON body must be an object')
    prompt = data.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValidationError('prompt must be a non-empty string')
    n = data.get('max_new_tokens', 32)
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValidationError('max_new_tokens must be an integer')
    if n <= 0 or n > max_new_tokens_limit:
        raise ValidationError(f'max_new_tokens must be in 1..{max_new_tokens_limit}')
    out = {'prompt': prompt, 'max_new_tokens': n}
    for key, default in (('stream', False), ('add_bos', True)):
        v = data.get(key, default)
        if not isinstance(v, bool):
            raise ValidationError(f'{key} must be a boolean')
        out[key] = v
    return out


def stats_payload(res):
    """GenerationResult -> JSON-serializable stats dict."""
    return {
        'text': res.text,
        'token_ids': [int(t) for t in res.token_ids],
        'prompt_tokens': int(res.prompt_tokens),
        'ms': round(float(res.ms), 3),
        'ms_per_token': round(float(res.ms_per_token), 3),
        'tokens_per_s': round(float(res.tokens_per_s), 3),
        'stop_reason': res.stop_reason,
    }


class App:
    def __init__(self, runtime, threads=6, max_new_tokens_limit=256, version=RUNTIME_VERSION,
                 api_key=None, allowed_hosts=None, max_connections=64):
        self.runtime = runtime
        self.threads = int(threads)
        self.max_new_tokens_limit = int(max_new_tokens_limit)
        self.version = version
        self.gen_lock = threading.Lock()
        self.api_key = api_key or None
        self.allowed_hosts = {str(h).lower()
                              for h in (allowed_hosts or DEFAULT_ALLOWED_HOSTS)}
        self.max_connections = max(1, int(max_connections))


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, max_connections=64):
        self.max_connections = max(1, int(max_connections))
        self._conn_sem = threading.BoundedSemaphore(self.max_connections)
        self._reject_q = queue.Queue(maxsize=64)
        self._reject_lock = threading.Lock()
        self._reject_close_lock = threading.Lock()
        self._reject_closing = False
        self._reject_stop = threading.Event()
        self._reject_closed = False
        self._reject_thread = threading.Thread(
            target=self._reject_loop, name='reject-worker', daemon=True)
        super().__init__(addr, handler)
        self._reject_thread.start()

    def process_request(self, request, client_address):
        if not self._conn_sem.acquire(blocking=False):
            # Hand the socket to the reject worker; never block the accept loop.
            close_now = False
            with self._reject_lock:
                if self._reject_closing:
                    close_now = True
                else:
                    try:
                        self._reject_q.put_nowait(request)
                    except queue.Full:
                        close_now = True
            if close_now:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._conn_sem.release()
            raise

    def _reject_connection(self, request):
        body = json.dumps({'error': 'too many connections'}).encode('utf-8')
        try:
            # Read the request first: sending 503 before the client writes can
            # race a RST on Windows and lose the response. Bound time/bytes.
            request.settimeout(0.2)
            data = b''
            need = None
            while len(data) < 65536:
                chunk = request.recv(4096)
                if not chunk:
                    break
                data += chunk
                if b'\r\n\r\n' in data:
                    head, rest = data.split(b'\r\n\r\n', 1)
                    for line in head.split(b'\r\n')[1:]:
                        if line.lower().startswith(b'content-length:'):
                            try:
                                need = int(line.split(b':', 1)[1].strip())
                            except ValueError:
                                need = 0
                            break
                    if need is None or len(rest) >= need:
                        break
            request.sendall(
                b'HTTP/1.1 503 Service Unavailable\r\n'
                b'Content-Type: application/json; charset=utf-8\r\n'
                b'Content-Length: ' + str(len(body)).encode('ascii') + b'\r\n'
                b'Connection: close\r\n\r\n' + body)
        except OSError:
            pass

    def _reject_loop(self):
        while not self._reject_stop.is_set():
            req = self._reject_q.get()
            if req is None:
                break
            try:
                self._reject_connection(req)
            except Exception:
                pass
            finally:
                try:
                    self.shutdown_request(req)
                except Exception:
                    pass

    def _take_reject_q(self):
        # Caller must hold _reject_lock.
        reqs = []
        while True:
            try:
                req = self._reject_q.get_nowait()
            except queue.Empty:
                return reqs
            if req is not None:
                reqs.append(req)

    def _close_sockets(self, reqs):
        for req in reqs:
            try:
                self.shutdown_request(req)
            except Exception:
                pass

    def server_close(self):
        with self._reject_close_lock:
            if self._reject_closed:
                return
            with self._reject_lock:
                self._reject_closing = True
                self._reject_stop.set()
                stale = self._take_reject_q()
                try:
                    self._reject_q.put_nowait(None)
                except queue.Full:
                    pass
            self._close_sockets(stale)
            self._reject_thread.join(timeout=1.0)
            with self._reject_lock:
                stale = self._take_reject_q()
            self._close_sockets(stale)
            super().server_close()
            with self._reject_lock:
                self._reject_closed = True

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_sem.release()


class LutHTTPServer(BoundedThreadingHTTPServer):
    def __init__(self, addr, app):
        self.app = app
        super().__init__(addr, Handler, max_connections=app.max_connections)

    def handle_error(self, request, client_address):
        # Client hangs up (RST / broken pipe) are routine, not server errors.
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30  # socket timeout for slow/stalled clients

    # ---- plumbing ---------------------------------------------------------
    def log_message(self, fmt, *args):
        sys.stderr.write('[http] %s - %s\n' % (self.address_string(), fmt % args))
        sys.stderr.flush()

    def log_request(self, code='-', size='-'):
        pass  # single log line is emitted in _dispatch with timing

    def _send_json(self, status, obj, headers=None):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _write_sse(self, event, data):
        chunk = 'event: %s\ndata: %s\n\n' % (event, json.dumps(data, ensure_ascii=False))
        self.wfile.write(chunk.encode('utf-8'))
        self.wfile.flush()

    def _read_body(self):
        cl = self.headers.get('Content-Length')
        if cl is None:
            raise ValidationError('Content-Length header is required')
        try:
            n = int(cl)
        except ValueError:
            raise ValidationError('invalid Content-Length')
        if n < 0:
            raise ValidationError('invalid Content-Length')
        if n > MAX_BODY_BYTES:
            if n <= 2 * MAX_BODY_BYTES:
                left = n  # drain a modestly oversized body so the client can read the 413
                while left > 0:
                    chunk = self.rfile.read(min(65536, left))
                    if not chunk:
                        break
                    left -= len(chunk)
            raise PayloadTooLarge(f'body exceeds {MAX_BODY_BYTES} bytes')
        body = self.rfile.read(n) if n else b''
        if len(body) != n:
            raise ValidationError('incomplete request body')
        return body

    # ---- HTTP methods -----------------------------------------------------
    def do_GET(self):
        self._dispatch('GET')

    def do_POST(self):
        self._dispatch('POST')

    def do_HEAD(self):
        self._dispatch('HEAD')

    def do_PUT(self):
        self._dispatch('PUT')

    def do_DELETE(self):
        self._dispatch('DELETE')

    def do_PATCH(self):
        self._dispatch('PATCH')

    def do_OPTIONS(self):
        self._dispatch('OPTIONS')

    def _dispatch(self, method):
        t0 = time.perf_counter()
        path = urlsplit(self.path).path
        self._note = ''
        status = 500
        try:
            status = self._route(method, path)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._note = 'client disconnected'
            self.close_connection = True
        except Exception as e:  # last resort: never kill the server on a request
            status = 500
            try:
                self._send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})
            except OSError:
                self.close_connection = True
        finally:
            ms = (time.perf_counter() - t0) * 1000.0
            note = (' (%s)' % self._note) if self._note else ''
            self.log_message('"%s %s" %s %s %.1fms', method, path, status, note, ms)

    def _route(self, method, path):
        allowed = ROUTES.get(path)
        if allowed is None:
            self._send_json(404, {'error': 'not found'})
            return 404
        if method not in allowed:
            self._send_json(405, {'error': 'method not allowed'}, {'Allow': ', '.join(allowed)})
            return 405
        if path == '/health':
            return self._health()
        return self._generate()

    # ---- handlers ---------------------------------------------------------
    def _health(self):
        app = self.server.app
        self._send_json(200, {'status': 'ok', 'model': MODEL_NAME, 'threads': app.threads,
                              'version': app.version})
        return 200

    def _generate(self):
        app = self.server.app
        try:
            check_post_headers(self.headers, api_key=getattr(app, 'api_key', None),
                               allowed_hosts=getattr(app, 'allowed_hosts', DEFAULT_ALLOWED_HOSTS))
        except HeaderError as e:
            self.close_connection = True
            self._send_json(e.status, {'error': str(e)}, {'Connection': 'close'})
            return e.status
        try:
            raw = self._read_body()
            params = parse_generate_request(raw, app.max_new_tokens_limit)
        except PayloadTooLarge as e:
            self.close_connection = True  # body not consumed; do not reuse the connection
            self._send_json(413, {'error': str(e)})
            return 413
        except ValidationError as e:
            self.close_connection = True
            self._send_json(400, {'error': str(e)})
            return 400
        if params['stream']:
            return self._generate_stream(params)
        with app.gen_lock:
            try:
                res = app.runtime.generate(params['prompt'],
                                           max_new_tokens=params['max_new_tokens'],
                                           add_bos=params['add_bos'])
            except Exception as e:
                self._send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})
                return 500
        self._send_json(200, stats_payload(res))
        return 200

    def _generate_stream(self, params):
        app = self.server.app
        with app.gen_lock:
            gen = None
            try:
                try:
                    gen = app.runtime.generate(params['prompt'],
                                               max_new_tokens=params['max_new_tokens'],
                                               stream=True, add_bos=params['add_bos'])
                    first = next(gen)
                except StopIteration:
                    first = None
                except Exception as e:
                    self._send_json(500, {'error': '%s: %s' % (type(e).__name__, e)})
                    return 500
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.send_header('X-Accel-Buffering', 'no')
                self.end_headers()
                self.close_connection = True
                result = None
                try:
                    while True:
                        try:
                            if first is not None:
                                ev, first = first, None
                            else:
                                ev = next(gen)
                        except StopIteration as stop:
                            result = stop.value
                            break
                        idx, tok, piece = ev
                        self._write_sse('token', {'index': int(idx), 'token_id': int(tok),
                                                  'text': piece})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    self._note = 'client disconnected'
                    result = None
                except Exception as e:
                    self._note = 'stream error'
                    try:
                        self._write_sse('error', {'error': '%s: %s' % (type(e).__name__, e)})
                    except OSError:
                        self._note = 'client disconnected'
                    result = None
                if result is not None:
                    try:
                        self._write_sse('done', stats_payload(result))
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        self._note = 'client disconnected'
                return 200
            finally:
                if gen is not None:
                    try:
                        gen.close()
                    except Exception:
                        pass


def create_server(runtime, host='127.0.0.1', port=8000, threads=6,
                  max_new_tokens_limit=256, version=RUNTIME_VERSION,
                  api_key=None, allowed_hosts=None, max_connections=64):
    app = App(runtime, threads=threads, max_new_tokens_limit=max_new_tokens_limit,
              version=version, api_key=api_key, allowed_hosts=allowed_hosts,
              max_connections=max_connections)
    return LutHTTPServer((host, int(port)), app)


def build_parser():
    ap = argparse.ArgumentParser(description='lut-bitnet HTTP server (single-worker, greedy)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--model-dir', default=None,
                    help='model dir (default: LUT_BITNET_MODEL_DIR or models/_cache/bitnet-2b4t)')
    ap.add_argument('--max-new-tokens-limit', type=int, default=256)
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
    if args.max_new_tokens_limit < 1:
        print('--max-new-tokens-limit must be >= 1', file=sys.stderr)
        return 2
    if args.max_connections < 1:
        print('--max-connections must be >= 1', file=sys.stderr)
        return 2
    from lut_bitnet import Runtime
    try:
        rt = Runtime(model_dir=args.model_dir, threads=args.threads)
    except Exception as e:
        print('failed to load model: %s: %s' % (type(e).__name__, e), file=sys.stderr)
        return 1
    httpd = None
    try:
        httpd = create_server(rt, args.host, args.port, args.threads, args.max_new_tokens_limit,
                              api_key=args.api_key,
                              allowed_hosts=_parse_allowed_hosts(args.allow_host),
                              max_connections=args.max_connections)
        host, port = httpd.server_address[:2]
        print('lut-bitnet HTTP server v%s on http://%s:%s (single-worker, threads=%d)'
              % (SERVER_VERSION, host, port, args.threads), file=sys.stderr, flush=True)
        httpd.serve_forever()
    except KeyboardInterrupt:
        print('interrupted, shutting down', file=sys.stderr)
    finally:
        if httpd is not None:
            httpd.server_close()
        rt.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
