# Батчевый HTTP-сервер lut-bitnet (`server/batched_server.py`)

Сервер с батчингом конкурентных запросов поверх сервисного движка `service/SvcEngine`
и планировщика `service/run_schedule_svc`. Только стандартная библиотека Python
(`ThreadingHTTPServer`, `threading`, `json`), без FastAPI/Flask и новых зависимостей.
Один процесс = одна загруженная модель BitNet-2B4T, жадная (greedy) генерация.

Отличие от `server/http_server.py`: там один `Runtime` и все `/generate` сериализуются
`threading.Lock` (один запрос за раз, без батчинга). Здесь HTTP-обработчики только
валидируют запросы и складывают их в очередь; один фоновый воркер собирает до
`--batch-size` запросов (или ждёт `--max-wait-ms`) и считает их одним вызовом
`run_schedule_svc(..., policy="refill", chunk_size=0, admit_order="longest")`.

## Архитектура

```
HTTP handler (ThreadingHTTPServer, поток на соединение)
  POST /generate
    -> check_post_headers() (Content-Type/Host/Origin/API-ключ до чтения тела)
    -> parse_generate_request() (переиспользуется server/http_server.py)
    -> tokenizer.encode(prompt, add_special_tokens=False).ids
       + [128000] если add_bos=true
    -> проверки: len(ids) <= max_S (192), len(ids)+max_new_tokens+1 <= cap (224)
    -> stream=false: BatchedApp.submit(): очередь deque под Condition (max_queue=64)
       -> ждёт threading.Event своего запроса -> один JSON; --queue-timeout-ms
          действует только для stream=false и только пока запрос в очереди (not in_batch),
          по истечении — 503 "queue wait timeout exceeded" и удаление из очереди
    -> stream=true : BatchedApp.submit_stream(): та же очередь + своя queue.Queue
       (лимит stream_queue_size=1024) -> 200 text/event-stream -> читает свою очередь
       и пишет SSE по мере генерации; обрыв клиента (select + MSG_PEEK) -> cancelled
       (таймаута очереди для stream нет — только отмена по обрыву клиента)
  GET /health -> читает queue/busy_batch под тем же Condition, не ждёт батч

Фоновый воркер (один поток, daemon):
  _collect_batch(): первый запрос из очереди + добор до batch_size
                    (ждёт не дольше max_wait_ms); отменённые (cancelled) запросы
                    пропускает (503 "request cancelled") и не занимают слот;
                    при stop() не начинает новый батч
  _process_batch():
    run_schedule_svc(engine, prompts_ids, Gs,
                     policy=refill, batch_cap=batch_size, chunk_size=0,
                     nthreads=threads, cache=PrefixKVCache, eos=128001,
                     admit_order=longest, on_token=worker_cb)
    -> on_token(req_idx, token_id, info) для каждого токена (prefill-первый и
       каждый decode-шаг батча): decode incremental piece и put_nowait в очередь
       streaming-запроса; неблокирующе, переполнение -> req.overflow
    -> строки requests по idx раскладываются по запросам батча
    -> tokenizer.decode(gen, skip_special_tokens=True)
    -> result / error + Event.set(); для streaming ещё ('done', result) в очередь
  ошибка планировщика -> 500 всем запросам батча, воркер продолжает работу

Остановка (Ctrl+C / server_close):
  app.stop(): stopping=True, ожидающие в очереди получают 503,
  воркер дожидается окончания текущего батча и выходит, engine.close() (если есть).
```

Движок: `SvcEngine(max_S=192, max_slots=8, cap=224, kv_dtype=fp32|bf16)` создаётся один
раз при старте. Прямой `SvcEngine(cap=...)` принимает `1..MAX_POS` (4096): RoPE-таблицы
ограничены 4096, `cap > 4096` отклоняется с `ValueError`; `B1FastStream.decode_step`
также проверяет `0 <= pos < cap`. KV-пул: fp32 0.1536 МБ/токен (8 слотов × 224 токена = 262.5 МиБ),
bf16 0.0768 МБ/токен (131.25 МиБ). `PrefixKVCache` (блоки по 16 токенов, LRU) по
умолчанию на 64 блока (fp32 ~157 МБ, bf16 ~79 МБ), `--cache-blocks 0` отключает кэш.
`--prefix-len 32` прогревает общий ChatML-префикс (`chat_prefix_ids`) в кэше в двух
вариантах: без BOS (`pref[:N]`) и с BOS (`[128000] + pref[:N-1]`), потому что при
`add_bos=true` (по умолчанию) запрос начинается с BOS 128000. Для запросов, текст которых
начинается с этого ChatML-префикса, prefill сокращается на N токенов.

## Запуск

```bat
:: из корня репозитория; DLL ядра и сервиса собираются build.py / service.py build
set LUT_BITNET_MODEL_DIR=D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t
python server\batched_server.py --host 127.0.0.1 --port 8000 --threads 6 ^
  --batch-size 8 --max-wait-ms 40
```

| Аргумент | По умолчанию | Смысл |
|---|---|---|
| `--host` | `127.0.0.1` | адрес прослушивания |
| `--port` | `8000` | порт |
| `--threads` | `6` | потоки OpenMP на батч/батч-шаг (1..16; 6 или 12 рекомендуется) |
| `--batch-size` | `8` | максимум запросов в батче (1..8, ≤ `SvcEngine.max_slots`) |
| `--max-wait-ms` | `40` | сколько ждать добора батча после первого запроса (0 = не ждать) |
| `--model-dir` | env `LUT_BITNET_MODEL_DIR` или `models/_cache/bitnet-2b4t` | каталог модели |
| `--kv-dtype` | `fp32` | тип KV: `fp32` (бит-в-бит с эталоном) или `bf16` (в 2 раза меньше KV) |
| `--max-new-tokens-limit` | `256` | верхняя граница `max_new_tokens` (дополнительно ограничена `cap`) |
| `--max-queue` | `64` | максимум ожидающих запросов (без учёта активного батча); сверху — 503 |
| `--policy` | `refill` | политика планировщика: `refill`, `static`, `continuous`, `decode-priority` |
| `--admit-order` | `longest` | порядок допуска: `longest` (LPT по `max_new_tokens`) или `fifo` |
| `--cache-blocks` | `64` | ёмкость `PrefixKVCache` в блоках по 16 токенов (0 = без кэша) |
| `--prefix-len` | `0` | длина прогреваемого ChatML-префикса, 0..48 (0 = не греть; нужен кэш) |
| `--queue-timeout-ms` | `0` | максимум ожидания в очереди до `503` для `stream=false` (0 = выключено; не действует после старта батча; stream отменяется по обрыву клиента) |
| `--api-key` | env `LUT_BITNET_API_KEY` (или выключено) | требовать `Authorization: Bearer <key>` или `X-API-Key: <key>` для `POST /generate` |
| `--allow-host` | `localhost,127.0.0.1,::1` | разрешённые hostname для `Host` и `Origin` (через запятую) |
| `--max-connections` | `64` | максимум одновременных HTTP-соединений; сверх — `503` JSON |

Логи пишутся в stderr: `[batched] batch B=8 gen_tokens=[...] wall=...ms`,
`[batched] 127.0.0.1 - "POST /generate" 200  123.4ms`.

## API

### `GET /health`

Не ждёт генерацию; отвечает во время работы батча.

```json
{"status": "ok", "batched": true, "threads": 6, "model": "bitnet-2b4t",
 "version": "0.1.3", "queue": 0, "busy_batch": 0}
```

`queue` — число ожидающих запросов в очереди; `busy_batch` — размер батча, который
сейчас обрабатывается воркером (0, если воркер простаивает).

### `POST /generate`

До чтения тела проверяются заголовки (как в `http_server.py`): `Content-Type:
application/json` иначе `415`; `Host` в `--allow-host` иначе `403`; `Origin` (если есть)
должен быть loopback из `--allow-host` и совпадать с `Host` по netloc либо по порту
(например, `Host: 127.0.0.1:8000` + `Origin: http://localhost:8000`) иначе `403`; при
заданном ключе — `Authorization: Bearer <key>` или `X-API-Key: <key>` иначе `401`. При
ошибке заголовков ответ — JSON с кодом, `Connection: close` и `close_connection=True`
(тело не читается, keep-alive после ошибки не используется). `GET /health` открыт без
ключа и фильтров.

Тело — JSON-объект (максимум 1 МиБ, иначе `413`):

```json
{"prompt": "The capital of France is", "max_new_tokens": 32, "add_bos": true}
```

| Поле | Тип | По умолчанию | Ограничения |
|---|---|---|---|
| `prompt` | string | — | обязателен, не пустой и не из одних пробелов |
| `max_new_tokens` | int | `32` | `1..--max-new-tokens-limit`; `len(prompt_ids)+max_new_tokens+1 <= 224` |
| `add_bos` | bool | `true` | добавить BOS 128000 в начало токенов (как `Runtime.generate`) |
| `stream` | bool | `false` | `true` → SSE `text/event-stream` (см. «Потоковый режим») |

Ответ `200 application/json`:

```json
{
  "text": " Paris. Paris is a city ...",
  "token_ids": [12366, 13, 12366, 374, ...],
  "prompt_tokens": 6,
  "ms": 6047.2,
  "ms_per_token": 302.36,
  "tokens_per_s": 3.307,
  "stop_reason": "length",
  "batch_size": 8,
  "ttft_ms": 1078.9
}
```

| Поле | Смысл |
|---|---|
| `text` | декодированный текст `tokenizer.decode(token_ids, skip_special_tokens=True)` |
| `token_ids` | сгенерированные токены (greedy, argmax) |
| `prompt_tokens` | число токенов промпта, включая BOS, если `add_bos=true` |
| `ms` | end-to-end время запроса от постановки в очередь (`BatchedApp.submit`) до готовности батча: включает ожидание в очереди, ожидание слота/добора батча и генерацию |
| `ms_per_token` | `ms / len(token_ids)` |
| `tokens_per_s` | `len(token_ids) / (ms / 1000)` (эффективная скорость запроса с учётом ожидания; не путать с суммарным throughput сервера) |
| `stop_reason` | `eos`, если последний токен == 128001, иначе `length` |
| `batch_size` | сколько запросов было в батче, в котором обработан этот запрос (1..`--batch-size`) |
| `ttft_ms` | от постановки в очередь до первого токена (включая очередь и ожидание в планировщике; время слота/добора тоже входит) |

`ms` здесь — пользовательская latency (включая очередь), в отличие от `http_server.py`,
где `ms` — только время `Runtime.generate` без ожидания блокировки. Поля `ttft_ms`
в `http_server.py` нет.

### Коды ошибок

| Код | Когда | Тело |
|---|---|---|
| `400` | некорректный JSON/типы/пустой `prompt`/`max_new_tokens` вне `1..limit`; промпт длиннее `max_S=192` (с BOS); `len(prompt_ids)+max_new_tokens+1 > cap=224`; нет/невалиден `Content-Length` | `{"error": "..."}` |
| `401` | задан API-ключ, но нет/неверный `Authorization: Bearer` или `X-API-Key` | `{"error": "..."}` |
| `403` | недопустимый `Host` или `Origin` (или `Origin` не совпадает с `Host`) | `{"error": "..."}` |
| `404` | неизвестный путь | `{"error": "not found"}` |
| `405` | известный путь с неподдерживаемым методом; заголовок `Allow` | `{"error": "method not allowed"}` |
| `413` | `Content-Length` > 1 МиБ | `{"error": "..."}` |
| `415` | нет или неверный `Content-Type` (`application/json` обязателен) | `{"error": "..."}` |
| `500` | ошибка планировщика/движка в батче (всем запросам батча) | `{"error": "Type: message"}` |
| `503` | очередь заполнена (`--max-queue`) — с `Retry-After: 1`; истёк `--queue-timeout-ms` (`"queue wait timeout exceeded"`); превышен `--max-connections` (`"too many connections"`, reject-worker без создания потока); или сервер останавливается | `{"error": "..."}` |

### Потоковый режим (SSE, real-time)

`stream=true` возвращает `Content-Type: text/event-stream; charset=utf-8` (статус 200)
и события SSE в формате `event: <name>\ndata: <json>\n\n`:

- `token` — `{"index": 0, "token_id": 128000-подобный int, "text": "<новый кусок текста>"}`;
  `index` идёт 0,1,2,... по порядку токенов запроса; `text` — инкрементальный декод
  (как в `Runtime.generate(stream=True)`), конкатенация кусков равна `done.text`.
  Первый токен (после prefill, `do_lm_head -> argmax`) приходит как `index=0`,
  затем каждый токен decode-шага; в батчевом decode-шаге колбэк вызывается для
  каждого запроса батча, порядок событий внутри запроса — по `index`.
- `done` — тот же JSON, что и non-stream ответ: `{text, token_ids, prompt_tokens, ms,
  ms_per_token, tokens_per_s, stop_reason, batch_size, ttft_ms}`. Для streaming
  `ttft_ms` измерен по фактическому времени первого токена от прихода запроса.
- `error` — `{"error": "..."}` при ошибке планировщика/пайплайна уже после старта
  потока (500 в батче) или при переполнении очереди событий; после `error` соединение
  закрывается, `done` не приходит.

Ошибки до старта потока возвращаются как JSON: 400 (валидация тела/промпта), 401/403/415
(заголовки/ключ/Host/Origin/Content-Type), 503 + `Retry-After: 1` (очередь запросов
заполнена, превышен `--max-connections` или сервер останавливается), 413/404/405/500 — как
у non-stream. `/health` во время стрима отвечает сразу.

Пример:

```bash
curl -N -s http://127.0.0.1:8000/generate -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_new_tokens":16,"stream":true}'
```

```python
import json, http.client
c = http.client.HTTPConnection('127.0.0.1', 8000, timeout=120)
c.request('POST', '/generate', json.dumps({'prompt': '2 + 2 =',
          'max_new_tokens': 16, 'stream': True}),
          {'Content-Type': 'application/json'})
r = c.getresponse()
ev, data = None, []
for line in r.fp:
    s = line.decode().rstrip('\r\n')
    if s.startswith('event: '): ev = s[7:]
    elif s.startswith('data: '): data.append(s[6:])
    elif s == '' and ev:
        d = json.loads('\n'.join(data))
        if ev == 'token': print(d['index'], d['token_id'], d['text'], end='', flush=True)
        if ev in ('done', 'error'):
            print('\n', ev, d)
            break
        ev, data = None, []
```

Устройство и ограничения стрима:

- **Один воркер/батч**: все streaming-запросы батча считаются одним
  `run_schedule_svc(..., on_token=...)`; HTTP-поток каждого запроса только читает
  свою `queue.Queue` и пишет в сокет. Токены приходят по мере генерации батча, а не
  пачкой в конце (для `refill`: токены всех запросов, попавших в батч).
- **Очередь событий**: у каждого stream-запроса своя ограниченная очередь
  (`stream_queue_size`, по умолчанию 1024 ≥ `max_new_tokens_limit`+служебные события).
  Воркер пишет `put_nowait` и никогда не блокируется на медленном клиенте; при
  переполнении запрос помечается `overflow`, дальнейшие события для него отбрасываются,
  обработчик дописывает `event: error` и закрывает соединение (остальные запросы батча
  не страдают). Меньший лимит очереди допустим, но тогда даже нормальный клиент может
  получить overflow, если не успевает читать.
- **Обрыв клиента**: в цикле ожидания событий обработчик проверяет закрытие сокета
  через `select.select(..., 0.05)` + `recv(1, MSG_PEEK) == b''`; при обрыве ставит
  `req.cancelled = True` и выходит. Если клиент оборвался до сборки батча, запрос
  пропускается в `_collect_batch` и не попадает в `schedule_fn`; если после старта —
  батч досчитывается, но события больше не пишутся. `BrokenPipe/ConnectionReset/OSError`
  при записи тоже помечают запрос `cancelled`. Остальные запросы и последующие вызовы
  работают. Отдельной отмены генерации внутри батча нет.
- **Таймаут очереди**: `--queue-timeout-ms` ограничивает ожидание в очереди до попадания
  в батч (`not in_batch`) только для `stream=false`; при истечении запрос удаляется из
  очереди, помечается `cancelled` и получает `503` с `"queue wait timeout exceeded"`,
  воркер продолжает работать. Для запроса, уже взятого в батч, таймаут не действует
  (ложных 503 нет). Гонка «таймаут после popleft» исключена общей блокировкой Condition.
  Для `stream=true` таймаута очереди нет: stream-запрос отменяется при обрыве клиента
  (до батча — не попадает в планировщик).
- **Таймаут сокета** 30 с (как у `http_server.py`) действует на запись/чтение;
  долгая пауза между токенами >30 с может закрыть соединение.
- SSE-события идут только в одном направлении (HTTP keep-alive не используется,
  `Connection: close`). TLS нет; `--api-key`/`LUT_BITNET_API_KEY` защищает
  `/generate`, `/health` открыт. `--max-connections` (по умолчанию 64) ограничивает
  одновременные соединения; сверх лимита `process_request` кладёт сокет в ограниченную
  очередь (64) и сразу возвращается — accept-loop не блокируется. `503` JSON
  `too many connections` (`Connection: close`) отправляет фоновый daemon reject-worker
  без создания потока на запрос; при переполнении очереди сокет закрывается без потока.
  Семафор освобождается после завершения потока. `server_close()` сериализует приём и
  закрытие reject-очереди: сокеты, пришедшие после начала закрытия, немедленно
  закрываются, уже поставленные в очередь — забираются drain'ом, reject-worker
  останавливается через sentinel и `join(timeout=1.0)`; повторный/параллельный
  `server_close()` безопасен.

Замеры стрима (локально Windows 11, Ryzen 5 5500U, fp32 KV, `--threads 6 --batch-size 8
--max-wait-ms 250`, 8 одновременных запросов, `G=12`, 96 токенов; время клиента):

| режим | wall | total p50 | total max | TTFT p50 | batch_size |
|---|---|---|---|---|---|
| batched non-stream | 4070 ms | 4066 ms | 4067 ms | — | 8 |
| batched SSE | 3837 ms | 3831 ms | 3832 ms | 986 ms | 8 |
| single-worker `http_server.py` SSE | 13233 ms | 8332 ms | 13230 ms | 7437 ms | 1 |

Токены во всех трёх режимах совпали; streaming в батчевом сервере не замедляет
генерацию (в пределах шума) и даёт первый токен сильно раньше завершения батча;
serial-сервер отдаёт первый токен последнего запроса только после ~7.4 с ожидания.

## Согласованность с `Runtime.generate`

Токенизация: `tokenizer.encode(prompt, add_special_tokens=False).ids`; при `add_bos=true`
в начало добавляется `128000` — это в точности совпадает с `Runtime.encode(prompt,
add_bos=True)` (проверено на промптах тестов). Декодирование текста:
`tokenizer.decode(ids, skip_special_tokens=True)`. Greedy-токены сервисного движка
(`SvcEngine` + `run_schedule_svc`) совпадают с `Runtime.generate` на тестовых промптах
(оба значения `add_bos`), см. `test_real_greedy_matches_runtime`. Префикс-кэш и батчевый
decode сервиса бит-в-бит с одиночным `B=1` (см. `service/service.py selftest` / `service/SCHEDULER.md`).
При `bf16` KV результат не обязан быть бит-в-бит с fp32 (см. `service/BF16_KV.md`).

## Замеры

Скрипт: `server/bench_batched.py` (запускает серверы в отдельных процессах, шлёт 8
одновременных запросов, `max_new_tokens` 16..24, разные длины промптов; 2 повторных
прогона с парным чередованием порядка `sequential`/`batched`; `Load` — загрузка хоста
`LoadSampler` 0.1 с). Подробные результаты — `server/bench_results.json`.

- `sequential`: `server/http_server.py` (`Runtime.generate`, B=1, запросы сериализуются);
  каждый запрос шёл с `stream=true`, TTFT измерен клиентом по первому SSE `token`.
- `batched`: `server/batched_server.py` (`--batch-size 8 --max-wait-ms 40 --policy refill
  --admit-order longest`, fp32 KV); TTFT — поле `ttft_ms` ответа.
- `prefix`: 8 промптов с общим 32-токенным ChatML-префиксом (с BOS), кэш прогрет
  (`--prefix-len 32`, `--cache-blocks 64`).
- `noprefix`: 8 разных вопросов без общего префикса (кэш включён, но без прогрева).
- `wall` — от старта всех запросов до последнего ответа; `tok/s` = суммарные
  сгенерированные токены / wall; `lat p50` и `TTFT p50` — по 8 запросам, мс;
  `RSS peak` — пик working set процесса сервера (MB, Windows).

Каждый прогон — 8 запросов, 160 сгенерированных токенов (Gs `[16,24,20,18,22,16,24,20]`).
В скобках — значения двух повторных прогонов (r0, r1); в колонках throughput/latency/TTFT —
медиана двух прогонов (для latency/TTFT — p50 по 8 запросам внутри прогона, затем медиана).
Батчевый сервер во всех прогонах собрал все 8 запросов в один батч (`batch_size=8` у всех
8 ответов, `batch_sizes` в JSON — `[8,8,8,8,8,8,8,8]`).

| Сценарий | Потоки | Сервер | Wall, с (r0/r1) | tok/s (медиана; r0/r1) | Latency p50, мс | TTFT p50, мс | Батч | RSS peak, МБ | Load %, r0/r1 |
|---|---|---|---|---|---|---|---|---|---|
| prefix (общий ChatML-префикс, кэш прогрет) | 6 | sequential (`http_server.py`) | 28.76 / 28.54 | 5.58 (5.56 / 5.61) | 15464 | 14141 | — | 1121 | 66 / 61 |
| prefix | 6 | **batched** (`refill`+`longest`) | **5.86 / 5.87** | **27.29** (27.32 / 27.26) | **5861** | **1067** | 8 | 1403 | 46 / 48 |
| prefix | 12 | sequential | 31.51 / 39.31 | 4.57 (5.08 / 4.07) | 18100 | 16570 | — | 1122 | 100 / 100 |
| prefix | 12 | **batched** | **4.95 / 4.83** | **32.71** (32.33 / 33.09) | **4891** | **884** | 8 | 1402 | 61 / 62 |
| noprefix (без общего префикса) | 6 | sequential | 19.08 / 19.05 | 8.39 (8.39 / 8.40) | 11576 | 9911 | — | 1121 | 69 / 69 |
| noprefix | 6 | **batched** | **6.61 / 6.43** | **24.53** (24.20 / 24.86) | **6521** | **1214** | 8 | 1319 | 61 / 54 |
| noprefix | 12 | sequential | 24.44 / 28.02 | 6.13 (6.55 / 5.71) | 14637 | 12668 | — | 1122 | 100 / 100 |
| noprefix | 12 | **batched** | **6.34 / 6.76** | **24.45** (25.23 / 23.67) | **6549** | **1302** | 8 | 1317 | 68 / 69 |

Итоги (по медианам):
- **Throughput (суммарные токены/с):** prefix t6 5.58 → 27.29 (**×4.9**), prefix t12
  4.57 → 32.71 (**×7.2**), noprefix t6 8.39 → 24.53 (**×2.9**), noprefix t12 6.13 → 24.45
  (**×4.0**). Батчевый сервер быстрее и за счёт батчевого decode, и за счёт быстрого
  prefill-ядра `SvcEngine` (у `Runtime.generate` prefill идёт по-токенно decode-шагом).
- **TTFT p50:** prefix t6 14141 → 1067 мс (×13), prefix t12 16570 → 884 мс (×19);
  noprefix t6 9911 → 1214 мс (×8), noprefix t12 12668 → 1302 мс (×9.7).
- **Latency p50 (полный ответ):** prefix 15464 → 5861 мс (t6), 18100 → 4891 мс (t12);
  noprefix 11576 → 6521 мс (t6), 14637 → 6549 мс (t12).
- **Память:** пик RSS батчевого сервера 1317–1403 МБ против 1121–1122 МБ у
  `http_server.py` (+196…+281 МБ: KV-пул 262.5 МиБ fp32, prefix-кэш до 64 блоков
  ~157 МБ fp32, в noprefix сценарии кэш заполнен меньше; `--kv-dtype bf16` уменьшает
  KV-пул и кэш вдвое, но в замерах не проверялся).
- `Load` — общая загрузка хоста (12 логических CPU) во время прогона, включает сам
  нагрузочный прогон: sequential t12 с 12 OpenMP-потоками упирается в 100%; t6 — 54–69%
  (плюс фон). Парные прогоны чередовали порядок серверов; разброс r0/r1 у sequential t12
  (31.5 vs 39.3 с) — вклад фоновой нагрузки/частот, знак выигрыша устойчив.

### `refill` vs `static` на батчевом сервере (R > B)

Те же промпты с общим ChatML-префиксом, `threads=12`, fp32, 2 повторных прогона с
чередованием; `static` — `admit_order=fifo`, `refill` — `admit_order=longest`
(рекомендация `service/SCHEDULER.md`).

| Сценарий | Политика | Wall, с (r0/r1) | tok/s (медиана; r0/r1) | Latency p50, мс (r0/r1) | TTFT p50, мс (r0/r1) | TTFT p90, мс (r0/r1) | RSS peak, МБ | Load %, r0/r1 |
|---|---|---|---|---|---|---|---|---|
| R=8, B=4 (2 батча по 4; 160 токенов) | `static` + `fifo` | 10.79 / 10.80 | 14.82 (14.83 / 14.82) | 8094 / 8016 | 3305 / 3226 | 6058 / 5991 | 1366 | 69 / 70 |
| R=8, B=4 | **`refill` + `longest`** | **10.14 / 10.50** | **15.51** (15.78 / 15.24) | 7606 / 7941 | 3109 / 3285 | 5928 / 6078 | 1365 | 66 / 68 |
| R=16, B=8 (2 батча по 8; 316 токенов) | `static` + `fifo` | 12.82 / 14.66 | 23.10 (24.66 / 21.55) | 9691 / 11188 | 4344 / 5058 | 7991 / 9241 | 1411 | 70 / 76 |
| R=16, B=8 | **`refill` + `longest`** | **13.05 / 13.18** | **24.09** (24.21 / 23.97) | 9786 / 9865 | 4361 / 4337 | 8095 / 8003 | 1411 | 71 / 67 |

- R=8, B=4 (R > B в 2 раза): `refill`+`longest` даёт +4–6% throughput по медиане
  (14.82 → 15.51 ток/с), latency p50 −3.5%, TTFT p50 на уровне/чуть лучше; батчи по 4
  запроса в обоих случаях.
- R=16, B=8: по медиане +4% (23.10 → 24.09 ток/с), но знак нестабилен по прогонам
  (r0: 12.82 c static vs 13.05 c refill, r1: 14.66 vs 13.18 при разном фоне 76% vs 67%);
  TTFT практически одинаковый. Здесь `max_new_tokens` узкий (16..24), поэтому длинного
  хвоста, который снимает LPT-порядок `longest`, почти нет; в `service/SCHEDULER.md`
  (Gs 16..32, R=16) `refill`+`longest` давал +20%. Вывод: в этом сценарии `refill`
  не хуже `static` и немного лучше при R > B; при R ≤ B (8 запросов, `batch_size=8`)
  оба варианта дают один батч и паритет.

## Проверки

```powershell
$env:LUT_BITNET_MODEL_DIR = 'D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t'
# быстрые mock-тесты (без модели/DLL) + реальные (skip, если нет весов/DLL/gcc)
python -m pytest server/test_batched.py -q
python -m pytest server/test_batched.py -q -k "not real"
python -m pytest server/test_batched.py -q -k "real"
# обычный сервер не сломан
python -m pytest server/test_http.py -q
# живой сервер
python server/batched_server.py --host 127.0.0.1 --port 8000 --threads 6
curl.exe -s http://127.0.0.1:8000/health
curl.exe -s -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"The capital of France is\",\"max_new_tokens\":8}"
# замеры
python server/bench_batched.py --threads 6,12 --reps 2 --out server/bench_results.json
```

Покрытие `server/test_batched.py`:
- mock (без модели): `/health`; 8 одновременных запросов собираются в один батч
  (batch_size=8, все ответы корректны, аргументы `run_schedule_svc`); разделение на
  несколько батчей при `batch_size=4`; одиночный запрос (batch_size=1); `add_bos=false`;
  `/health` во время занятого батча; переполнение очереди → 503 + `Retry-After`;
  ошибка планировщика → 500 и воркер жив; обрыв клиента во время батча не ломает воркер;
  `stop()` завершает текущий батч, ожидающим отдаёт 503; `stop_reason=eos`;
  коды 400/404/405/413, лимиты `max_S`/`cap`, отсутствие `Content-Length`;
  streaming (SSE) — в `server/test_batched_stream.py` (см. «Что проверено»).
- real (модель + DLL + gcc): `/health`; greedy `token_ids`/`text`/`prompt_tokens`/
  `stop_reason` совпадают с `Runtime.generate` на 4 промптах с `add_bos=true` и одном
  с `add_bos=false` (G=8); 8 одновременных запросов батчатся (batch_size ≥ 2) и
  совпадают с `Runtime.generate`; лимиты `max_S`/`cap` → 400.

## Ограничения

- **SSE только в `/generate` батчевого сервера:** `stream=true` работает как описано в
  «Потоковый режим»; отдельного endpoint/отмены генерации нет, события одного
  запроса буферизуются в ограниченной очереди (см. выше).
- **Только greedy:** нет сэмплирования/температуры/top-p/сида; число потоков только
  на весь сервер (`--threads`).
- **Контекст:** `max_S=192` токена (включая BOS) на промпт; `prompt + max_new_tokens + 1
  <= cap=224`; `max_new_tokens <= --max-new-tokens-limit` (256 по умолчанию). Длинные
  промпты (>192 токенов) и сумма >224 отклоняются с 400, а не режутся.
- **Батч до 8** (`SvcEngine.max_slots=8`), `batch_size` фиксирован на процесс.
  Ожидание добора `--max-wait-ms` добавляется к latency одиночного запроса.
- **Очередь:** до `--max-queue` ожидающих (по умолчанию 64), сверх — 503. Активный батч
  в лимит не входит. Приоритетов нет; `--queue-timeout-ms` (по умолчанию 0 = выключено)
  ограничивает ожидание в очереди. Отменённые stream-запросы не занимают слот батча.
- **Обрыв клиента:** запрос уже в батче не отменяется (воркер его досчитывает), результат
  просто некому отправить; воркер и остальные запросы не страдают. Ожидающий streaming
  запрос оборвавшегося клиента отменяется до батча и не попадает в планировщик;
  ожидающий non-stream запрос отменённого клиента (до появления таймаута очереди) будет
  обработан. Для streaming обработчик помечает запрос `cancelled` и перестаёт писать
  события, но генерация в батче досчитывается.
- **Медленный streaming-клиент:** очередь событий на запрос ограничена
  (`stream_queue_size=1024`); при переполнении — `event: error` и закрытие соединения,
  воркер при этом не блокируется и остальной батч не страдает.
- **Один процесс = одна модель**, без горячей перезагрузки; `--model-dir` меняет
  `LUT_BITNET_MODEL_DIR` в процессе.
- **Без TLS; API-ключ опционален.** По умолчанию ключ не задан — защита ограничена
  проверками `Content-Type`/`Host`/`Origin` (loopback по умолчанию). Ключ задаётся
  `--api-key`/`LUT_BITNET_API_KEY` (`Authorization: Bearer <key>` или `X-API-Key`).
  CORS-заголовки не отдаются; чужие `Origin` отклоняются. Наружу — только через reverse
  proxy с TLS и аутентификацией. Таймаут сокета обработчика 30 с (как в `http_server.py`);
  лимит тела 1 МиБ; `--max-connections` (по умолчанию 64).
- **Память:** `SvcEngine` (KV-пул 262.5 МиБ fp32 / 131.25 МиБ bf16) + `PrefixKVCache`
  (64 блока: ~157 МБ fp32 / ~79 МБ bf16) + кэши LUT-кодов; пик RSS на замерах ~1.3–1.4 ГБ
  (больше, чем ~1.1 ГБ у `http_server.py`), подробности в таблице.
- **Политики:** по умолчанию `refill`+`longest` (лучше при R > B, см.
  `service/SCHEDULER.md`); при R ≤ B выигрыш к `static` ~0, а `longest` может ухудшать
  TTFT коротких запросов. `static`, `continuous`, `decode-priority`, `fifo` доступны
  флагами для экспериментов.

## Что проверено и что нет

Проверено локально (Windows 11, gcc 15.2, Python 3.10, fp32 KV):
- `server/test_batched.py` — все mock- и real-тесты; `server/test_http.py` — не сломан.
- streaming: `server/test_batched_stream.py` — mock-тесты (SSE-формат, порядок `index`,
  инкрементальность, 400/503 JSON до старта, `error` в процессе, обрыв клиента,
  переполнение очереди, смешанные stream/non-stream в одном батче) + real-тесты
  (4 одновременных stream-запроса, токены/текст совпадают с `Runtime.generate` и
  non-stream batched, первый токен приходит до конца батча, обрыв одного клиента не
  ломает остальных, 401/403/415/503 и keep-alive; вместе с `test_http.py` и
  `test_batched.py` — 46 passed (Windows, 30.12.2026, с моделью; mock-часть — 35 passed,
  11 real; полный прогон ~110 с, mock ~25 с).
- `service/test_lanes.py` — bit-exact B1..B4; `service/service.py selftest --threads 6`
  (fp32 и bf16) — `ALL_OK: True` на Windows и в Docker Linux. Попутно исправлен баг
  bf16 `gen_single_fast`: в `service/bitnet_service.c` локальный `BnLmArg` не
  инициализировал новые поля `Q`/`scales` после добавления int8 `lm_head` (мусорный
  указатель → access violation); теперь `Q=NULL`, `scales=NULL`.
- Docker (`lut-bitnet-test`, Ubuntu 24.04): `python3 build.py` + `service/service.py
  build`, затем `pytest server/test_batched.py server/test_batched_stream.py -q` —
  **29 passed** на момент до Block 3 (94.9 с, включая real-тесты); после Block 3–4
  Linux-прогон не повторялся (Windows, 30.12.2026: 46 passed — `test_http.py` 12,
  `test_batched.py` 21, `test_batched_stream.py` 13; из них mock 35 / real 11).
- живой сервер (`curl`/urllib), 8 одновременных запросов, замеры `bench_batched.py`.
- `refill` vs `static` на R=8/B=4 и R=16/B=8 (см. таблицу).

Исторические прогоны (до Block 3–4, для сравнения): в Docker (`lut-bitnet-test`, Ubuntu 24.04,
gcc, Python 3.10, репозиторий и модель смонтированы в `/work` и `/model`) `python3 build.py`,
`python3 service/service.py build`, затем `python3 -m pytest server/test_batched.py -q` →
**17 passed** (50.4 с, включая real-тесты с моделью); на Windows `server/test_batched.py` —
17 passed (38.4 с), `server/test_http.py` — 9 passed (14.9 с). Живой CLI-сервер на Windows:
`/health` 200, `/generate` 200 (`batch_size=1`, `text=" Paris. ..."`), `curl.exe /health` → 200.
(`stream=true` теперь SSE, см. выше; старый 400-тест удалён.)

Не проверено / ограничения замеров:
- bf16-KV для батчевого сервера не бенчмаркался (только fp32; bf16 проверен в
  `service/test_bf16.py` / `service/BF16_KV.md`).
- Хост во время замеров общий (фоновая нагрузка менялась, `Load` в таблице); числа —
  парные/повторные на одном хосте (Ryzen 5 5500U), не гарантия на другой машине.
- Нет длительного нагрузочного/soak-теста, профиля с EOS-ранними остановками и
  смешанным реальным трафиком, нет проверки на нескольких клиентах/прокси.
- Отмена запроса уже в батче не реализована (запрос досчитывается в батче);
  для streaming прекращается постановка событий в очередь, а оборвавшийся до батча
  stream-запрос отменяется и в планировщик не попадает.
- Нет TLS/лимитов частоты; API-ключ опционален; не проверялась работа за reverse proxy.
