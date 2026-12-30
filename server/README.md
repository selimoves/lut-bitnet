# HTTP-сервис lut-bitnet

Минимальный HTTP-сервер поверх `lut_bitnet.Runtime` на стандартной библиотеке Python
(`http.server.ThreadingHTTPServer`, `json`, `urllib.parse`) — без FastAPI/Flask и других
зависимостей. Один процесс = одна загруженная модель BitNet-2B4T, жадная (greedy) генерация.

## Запуск

```bat
:: из корня репозитория; DLL должна быть собрана (python build.py)
set LUT_BITNET_MODEL_DIR=D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t
python server\http_server.py --host 127.0.0.1 --port 8000 --threads 6
```

Аргументы:

| Аргумент | По умолчанию | Смысл |
|---|---|---|
| `--host` | `127.0.0.1` | адрес прослушивания |
| `--port` | `8000` | порт |
| `--threads` | `6` | потоки ядра на запрос (1..16; 6 или 12 рекомендуется) |
| `--model-dir` | env `LUT_BITNET_MODEL_DIR` или `models/_cache/bitnet-2b4t` | каталог модели |
| `--max-new-tokens-limit` | `256` | верхняя граница `max_new_tokens` |
| `--api-key` | env `LUT_BITNET_API_KEY` (или выключено) | требовать `Authorization: Bearer <key>` или `X-API-Key: <key>` для `POST /generate` |
| `--allow-host` | `localhost,127.0.0.1,::1` | разрешённые hostname для `Host` и `Origin` (через запятую) |
| `--max-connections` | `64` | максимум одновременных соединений; сверх — `503` JSON |

Путь к DLL: `build/bitnet_lut.dll` или env `LUT_BITNET_DLL`.
Остановка: `Ctrl+C` (сервер закрывает сокет и вызывает `Runtime.close()`).
Логи запросов пишутся в stderr: `[http] 127.0.0.1 - "POST /generate" 200  1757.6ms`
(у потоковых запросов время — полная длительность стрима; при обрыве клиента добавляется
`(client disconnected)`).

## Эндпоинты

### `GET /health`

Не берёт блокировку генерации, отвечает даже во время занятого `/generate`.
Открыт без API-ключа, `Content-Type` и `Host`/`Origin`-фильтра.

```json
{"status": "ok", "model": "bitnet-2b4t", "threads": 6, "version": "0.1.3"}
```

### `POST /generate`

До чтения тела проверяются заголовки (иначе JSON с кодом и `Connection: close`,
соединение не переиспользуется):

- `Content-Type` media type (до `;`) должен быть `application/json` — иначе `415`;
- `Host` hostname (lowercase, без порта, IPv6 в `[]`) должен входить в `--allow-host`
  (по умолчанию только loopback) — иначе `403`;
- если есть `Origin`: его hostname тоже должен быть в `--allow-host`, а `netloc`/порт
  совпадать с `Host` — иначе `403` (защита от DNS rebinding);
- если задан `--api-key`/`LUT_BITNET_API_KEY`: нужен `Authorization: Bearer <key>`
  или `X-API-Key: <key>` (сравнение через `hmac.compare_digest`) — иначе `401`.

Тело — JSON-объект (максимум 1 МиБ, иначе `413`):

```json
{"prompt": "The capital of France is", "max_new_tokens": 32, "stream": false, "add_bos": true}
```

| Поле | Тип | По умолчанию | Ограничения |
|---|---|---|---|
| `prompt` | string | — | обязателен, не пустой и не из одних пробелов |
| `max_new_tokens` | int | `32` | `1..--max-new-tokens-limit` |
| `stream` | bool | `false` | |
| `add_bos` | bool | `true` | |

**Без stream** (`stream=false`) — ответ `200 application/json`:

```json
{
  "text": " Paris. Paris is a city that is known for its rich history, culture,",
  "token_ids": [12366, 13, 12366, 374, 264, 3363, 430, 374, ...],
  "prompt_tokens": 6,
  "ms": 2622.33,
  "ms_per_token": 128.325,
  "tokens_per_s": 7.793,
  "stop_reason": "length"
}
```

`stop_reason`: `length` или `eos`. Декодирование строго жадное (argmax), температура/top-p/сид
не поддерживаются — результат детерминирован и совпадает с `Runtime.generate(...)`.

**Со stream** (`stream=true`) — ответ `200 text/event-stream; charset=utf-8` (SSE,
формат Server-Sent Events). Заголовки: `Cache-Control: no-cache`, `Connection: close`,
`X-Accel-Buffering: no`; тело заканчивается закрытием соединения (без `Content-Length`).
Каждое событие — `event: <имя>\ndata: <одна строка JSON>\n\n`:

```
event: token
data: {"index": 0, "token_id": 12366, "text": " Paris"}

event: token
data: {"index": 1, "token_id": 13, "text": "."}

event: done
data: {"text": " Paris. Paris is a city...", "token_ids": [12366, 13, ...], "prompt_tokens": 6,
       "ms": 1756.675, "ms_per_token": 135.504, "tokens_per_s": 7.38, "stop_reason": "length"}
```

- `token` — очередной сгенерированный токен: `index` (с 0), `token_id`, `text` (кусок текста
  после декодирования; может быть пустым, например для спецтокена EOS). Конкатенация всех
  `text` равна `text` в `done`.
- `done` — финальное событие со статистикой (те же поля, что у non-stream ответа).
- `error` — ошибка во время стрима: `{"error": "..."}`, после него `done` не отправляется,
  соединение закрывается. Ошибки до первого токена (валидация, сбой модели) возвращаются
  обычным JSON с кодом `400`/`500`.

Если клиент отключился посреди стрима, сервер это замечает на ближайшей записи
(`BrokenPipeError`/`ConnectionResetError`), закрывает генератор, освобождает блокировку и
продолжает обслуживать следующие запросы.

### Коды ошибок

| Код | Когда | Тело |
|---|---|---|
| `400` | некорректный JSON, не объект, пустой `prompt`, неверные типы/границы `max_new_tokens`, нет/невалиден `Content-Length` | `{"error": "..."}` |
| `401` | задан API-ключ, но нет/неверный `Authorization: Bearer` или `X-API-Key` | `{"error": "..."}` |
| `403` | недопустимый `Host` или `Origin` (или `Origin` не совпадает с `Host`) | `{"error": "..."}` |
| `404` | неизвестный путь | `{"error": "not found"}` |
| `405` | известный путь с неподдерживаемым методом (например `GET /generate`, `POST /health`); заголовок `Allow` | `{"error": "method not allowed"}` |
| `413` | `Content-Length` > 1 МиБ | `{"error": "..."}` |
| `415` | нет или неверный `Content-Type` (`application/json` обязателен) | `{"error": "..."}` |
| `500` | ошибка модели/рантайма (например, промпт длиннее `MAX_POS`) | `{"error": "Type: message"}` |
| `503` | превышен `--max-connections`: сокет обрабатывает reject-worker без создания потока (соединение закрывается) | `{"error": "too many connections"}` |

Ошибки заголовков (`401`/`403`/`415`) возвращаются до чтения тела с `close_connection=True`
и заголовком `Connection: close` — keep-alive после них не используется; следующий запрос
нужно отправлять на новом соединении. `POST /generate` с корректными заголовками может
использовать HTTP/1.1 keep-alive.

## Примеры

### curl (bash / cmd)

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","max_new_tokens":16}'

curl -s -N -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","max_new_tokens":16,"stream":true}'
```

В PowerShell 5.1 `curl.exe` ломает кавычки в inline-JSON, поэтому либо кладите тело в файл,
либо используйте `Invoke-RestMethod` / `Invoke-WebRequest`:

```powershell
# non-stream
$body = @{ prompt = 'The capital of France is'; max_new_tokens = 16 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/generate -Method Post `
  -ContentType 'application/json' -Body $body

# stream (SSE приходит одним текстом после окончания генерации)
$body = @{ prompt = 'The capital of France is'; max_new_tokens = 8; stream = $true } | ConvertTo-Json
(Invoke-WebRequest -Uri http://127.0.0.1:8000/generate -Method Post `
  -ContentType 'application/json' -Body $body).Content

# curl.exe с телом из файла
'{"prompt":"The capital of France is","max_new_tokens":16}' | Set-Content -Encoding ascii req.json
curl.exe -s -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" --data-binary "@req.json"
```

### Python (stdlib, потоковое чтение SSE)

```python
import json, urllib.request

def post(body):
    req = urllib.request.Request(
        'http://127.0.0.1:8000/generate',
        data=json.dumps(body).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    return urllib.request.urlopen(req, timeout=120)

with post({'prompt': 'Once upon a time', 'max_new_tokens': 32, 'stream': True}) as r:
    event = None
    for raw in r:
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('event: '):
            event = line[7:]
        elif line.startswith('data: '):
            data = json.loads(line[6:])
            if event == 'token':
                print(data['text'], end='', flush=True)
            elif event == 'done':
                print('\n', data['ms_per_token'], 'ms/token', data['stop_reason'])
            elif event == 'error':
                print('\nerror:', data['error'])
```

`python -c` с `requests` не нужен — сервер совместим с любым HTTP/1.1-клиентом.
Для SSE-клиентов с `http.client`/`urllib` чтение идёт до закрытия соединения сервером.

## Ограничения

- **Single-worker (один запрос за раз).** Модель загружается один раз; все `/generate`
  (и потоковые, и обычные) сериализуются одним `threading.Lock` в `App.gen_lock`. Второй
  запрос ждёт освобождения блокировки, а не получает 503. `/health` блокировку не берёт.
  Потоки HTTP-сервера (`ThreadingHTTPServer`) позволяют параллельно принимать соединения,
  но сама генерация выполняется последовательно.
- **Только greedy.** Нет сэмплирования, температуры, top-p, штрафов, сида; нельзя сменить
  число потоков на запрос (только `--threads` при запуске).
- **Одна модель на процесс**, без горячей перезагрузки.
- **Без TLS; API-ключ опционален.** По умолчанию ключ не требуется — защита ограничена
  проверкой `Content-Type`/`Host`/`Origin` для `POST /generate` (loopback по умолчанию).
  Ключ задаётся `--api-key` или `LUT_BITNET_API_KEY`; `/health` всегда открыт. CORS-заголовки
  не отдаются, чужие `Origin` отклоняются. Наружу — только за reverse proxy (nginx/Caddy)
  с TLS, аутентификацией, лимитами и, при необходимости, буферизацией SSE отключённой
  (`proxy_buffering off`).
- **Лимит тела 1 МиБ**, таймаут сокета 30 с и лимит одновременных соединений
  `--max-connections` (по умолчанию 64); при исчерпании `process_request` кладёт сокет
  в ограниченную очередь (64) и сразу возвращается — accept-loop не блокируется. `503`
  JSON `too many connections` (`Connection: close`) отправляет фоновый daemon
  reject-worker без создания потока на запрос; при переполнении очереди сокет
  закрывается. Семафор освобождается после завершения потока. `server_close()`
  сериализует приём и закрытие reject-очереди: сокеты, пришедшие после начала
  закрытия, немедленно закрываются, уже поставленные в очередь — забираются
  drain'ом, reject-worker останавливается через sentinel и `join(timeout=1.0)`;
  повторный/параллельный `server_close()` безопасен.
  Стрим без `Content-Length` держит соединение до `done`/`error`; при обрыве клиента
  генерация останавливается на ближайшем токене (до этого момента блокировка занята).
- **Нет отмены по таймауту генерации и нет очереди с приоритетами/лимитом ожидающих.**
  Ожидающие запросы стоят в очереди за `gen_lock` без таймаута (для таймаута очереди и
  отмены используйте батчевый сервер `server/batched_server.py`).
- **Батчинг не подключён:** каждый запрос — отдельный B=1 проход `Runtime.generate`.

## Как позже встроить `service/SvcEngine`

`App` в `server/http_server.py` — единственное место, где HTTP-слой касается рантайма:
`App.runtime.generate(prompt, max_new_tokens=..., stream=..., add_bos=...)` под `gen_lock`.
Чтобы перейти на батчинг/непрерывную обработку из `service/service.py`:

1. Поднять `SvcEngine(max_S=..., max_slots=8, cap=...)` (и, для B=1, `B1FastStream`)
   один раз при старте; при желании оставить `Runtime` для fallback/сравнения.
2. Заменить `gen_lock` + прямой вызов на очередь запросов и фоновый диспетчер
   (аналог `run_schedule_svc` / `gen_single_fast`): каждый HTTP-запрос кладёт задачу
   `(prompt_ids, max_new_tokens, on_token_callback)` в очередь и читает события токенов из
   `queue.Queue`/`asyncio.Queue`. Диспетчер на каждом шаге собирает до 8 активных слотов
   (равные позиции/чанки — как в `run_schedule_svc`) и вызывает `SvcEngine.decode_batch`
   либо `B1FastStream` для одиночного запроса.
3. Потоковый HTTP-ответ просто пересылает события из очереди в SSE `token`/`done`; при
   обрыве клиента помечает задачу отменённой, диспетчер освобождает слот (и при
   необходимости сохраняет KV в `PrefixKVCache` для повторного использования префикса).
4. `GET /health` расширить полями `active_slots`, `queue_depth`, `cache_hits`; при
   переполнении очереди возвращать `429/503` с `Retry-After`.
5. Валидацию, формат ответов, SSE и обработку ошибок оставить без изменений — они уже
   отвязаны от `Runtime`.
