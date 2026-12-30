# Changelog

## v0.1.3 — 30.12.2026

Патч-релиз: валидация `slot` и close-race reject-очереди.

- **Контракт сервиса:** `SvcEngine._check_slot` проверяет, что `slot` — целое (`int`/`np.integer`, не `bool`) в диапазоне `0..max_slots-1`, и возвращает `int`; используется в `prefill`, `decode_batch` (для каждого элемента `slots`) и `copy_blocks_in`. `None`, `True`/`False`, `'0'`, `1.5`, отрицательные и `>= max_slots` дают `ValueError` до `int()`/C-вызовов (в том числе под `python -O`); валидные `int`/`np.int64` работают как раньше.
- **HTTP-сервер:** `BoundedThreadingHTTPServer` сериализует `process_request` и `server_close` через `_reject_lock`/`_reject_close_lock` и флаг `_reject_closing`: при закрытии поздние отклонённые сокеты немедленно закрываются (`shutdown_request`), сокеты из reject-очереди забираются drain'ом, reject-worker останавливается через sentinel и `join(timeout=1.0)`; повторный/параллельный `server_close()` безопасен, `BatchedHTTPServer`/`LutHTTPServer` не затронуты.
- **Документация и версия:** синхронизированы версия `0.1.3` (пакет, сервер, CI/wheel, `server/README.md`, `server/BATCHED.md`, `docs/INSTALL.md`).

## v0.1.2 — 30.12.2026

Патч-релиз: границы KV-контекста и неблокирующий 503.

- **Границы `cap`/`pos`:** `SvcEngine(cap=...)` проверяет `1..MAX_POS` (4096), а `B1FastStream.decode_step` — `pos` в пределах `MAX_POS` (`bf5dd39`), чтобы прямой API не выходил за таблицы RoPE.
- **Контракт сервиса:** `SvcEngine.copy_blocks_in(slot, payloads)` отклоняет не-`list`/`tuple` (включая `None`) явным `ValueError` до `len()`/индексации и записи в KV; остальные проверки сохранены.
- **HTTP-сервер:** при исчерпании `--max-connections` `process_request` не блокирует accept-loop чтением запроса клиента: сокет попадает в ограниченную очередь (64) и обрабатывается одним daemon reject-worker (503 JSON `too many connections`, `Connection: close`, таймаут 0.2 с, до 64 КиБ); при переполнении очереди сокет закрывается; `server_close()` останавливает воркер и закрывает остаток очереди.
- **Документация и версия:** синхронизированы версия `0.1.2` (пакет, сервер, CI/wheel) и описание reject-worker в `server/README.md`/`server/BATCHED.md`.

## v0.1.1 — 30.12.2026

Аудит-hardening, батчевый HTTP-сервер и исправление bf16 B=1 decode.

- **Батчевый HTTP-сервер** (`server/batched_server.py`): очередь + воркер собирает до 8 запросов (`--batch-size`, `--max-wait-ms`), `run_schedule_svc` с политикой `refill`/`longest` и prefix-KV-кэшем; JSON и real-time SSE (`stream=true`, события `token`/`done`/`error` по мере генерации через `on_token`); лимиты `max_S=192`/`cap=224`, `--max-queue 64`, `--queue-timeout-ms`; на 8 одновременных запросах throughput ×4.9–7.2 к последовательному серверу (`server/BATCHED.md`).
- **Исправление bf16 B=1 decode:** в `service/bitnet_service.c` локальный `BnLmArg` не инициализировал поля `Q`/`scales` после добавления int8 `lm_head` (мусорный указатель → access violation); теперь `Q=NULL`, `scales=NULL`.
- **Корректность и контракты сервиса:** синхронизированы все воркеры спин-пула на поколение; честный `service selftest` (возврат `all_ok`, exit code 0/1, учёт `f_fast_b1_vs_mode1_greedy`/`g_prefix_cache_unit`/`h_bf16_unit`, проверки без `assert` — работают под `python -O`); явная валидация входов `SvcEngine`/`run_schedule_svc` (`ValueError` вместо выхода за буферы) и `template_payloads` в `PrefixKVCache`; `LUT_BITNET_CACHE_DIR` для read-only модели (кэши `lut_codes/` и `lm_head_int8.bin` в записываемом каталоге); `resolve_model_dir` требует только `model.safetensors` и `tokenizer.json`.
- **HTTP-безопасность и очередь:** проверка `Content-Type: application/json` (415), `Host`/`Origin` (403, `--allow-host`, по умолчанию loopback), опциональный API-ключ `--api-key`/`LUT_BITNET_API_KEY` (`Authorization: Bearer` или `X-API-Key`, 401; `/health` открыт); лимит одновременных соединений `--max-connections` (503 до создания потока); таймаут очереди `--queue-timeout-ms` и отмена ожидающих/оборванных stream-запросов без потери слота батча.
- **C/lifecycle:** исправлены хвосты attention при `head_dim % 8 != 0` (`attn_heads_range`, `attn_heads_range_bf16`); буферы `SvcEngine` минимум 8 строк; пул освобождается только при закрытии последнего `Runtime` для данного DLL; `Runtime.close()` закрывает повторное использование (`RuntimeError("Runtime is closed")`) и общий decode-модель в `B1FastStream`.
- **Docker/CI:** `Dockerfile` без `ENTRYPOINT`, `CMD ["bash"]`, `LUT_BITNET_MARCH=x86-64-v3`; `.dockerignore`; `LUT_BITNET_MARCH` для `build.py`/`service.py` (по умолчанию `native`); CI добавляет контрактные/mock-тесты, `tests/pool_smoke.c`, сборку/загрузку `bitnet_service.so`, проверку wheel в чистом target и job `docker-linux`; `service selftest` с весами в CI не запускается (модель не скачивается).
- **Документация и версия:** синхронизированы `README.md`, `server/README.md`, `docs/INSTALL.md`, `server/BATCHED.md`, `service/*.md`; версия `0.1.1` (пакет, сервер, CI, wheel).

## v0.1.0 — 30.12.2026

Первый релиз: установка как Python-пакет (`pyproject.toml`, entry point `lut-bitnet`).

- **C-ядро** (`lut_bitnet/csrc/bitnet_lut.c`): AVX2/FMA + OpenMP + спиновый пул, тернарные LUT-матрицы (k5/T8 decode, k4/T4 prefill/batch), fused-шаг на 30 слоёв, BF16 `lm_head`; Windows (MSYS2 UCRT64, `.dll`) и Linux x86-64 (`.so`).
- **Python-пакет `lut_bitnet`**: `Runtime`, `generate`/`prefill`/`batch_generate`, потоковый вывод, кэш LUT-кодов, `selftest`, `bench`, CLI `python -m lut_bitnet` и `lut-bitnet`.
- **Сервисный слой** (`service/`): prefix-KV-кэш, батчевый decode B≤8, 4-полосный батч B≤4, bf16-KV (опция), политика планировщика `refill`, непрерывный/статический batching, длинный контекст до S=2048.
- **HTTP/SSE-сервер** (`server/`): `GET /health`, `POST /generate` (JSON и SSE), только стандартная библиотека.
- **`lm_head`**: исследование DRAM-bound (~18–25 мс, 28–38% decode); опциональный lossy int8 weight-only режим (`Runtime(lm_head_dtype="int8")` / `LUT_BITNET_LM_HEAD=int8`): слой ×1.8–2.0, decode ×1.12–1.16, NLL +0.00155, argmax 98.4% (`docs/LM_HEAD.md`).
- **Инфраструктура**: `Dockerfile` (Ubuntu 24.04), CI (Windows + Linux + packaging), `pyproject.toml`/entry point `lut-bitnet`, `docs/INSTALL.md`, `docs/LONG_CONTEXT.md`.
