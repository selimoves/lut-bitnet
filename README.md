# lut-bitnet

Точный CPU-рантайм для тернарной LLM **BitNet-2B4T** (2.084 млрд тернарных весов, 30 слоёв) на таблицах подстановки (LUT): без умножений на веса, с FP32-активациями и результатом, совпадающим с fp32-эталоном.

> Код выделен из исследовательского проекта [selimoves/ai-research](https://github.com/selimoves/ai-research) (раунды 7–10). Здесь — продуктовая часть: runtime, CLI, сервисный слой и тесты.

## Что внутри

- **C-ядро** (`lut_bitnet/csrc/bitnet_lut.c`): AVX2/OpenMP + спиновый пул; тернарные матрицы кодируются в таблицы (k5/T8 для decode, k4/T4 для prefill/batch), fused-шаг на 30 слоёв, C-нормы/ReLU²/внимание/RoPE, BF16 `lm_head`.
- **Python-пакет `lut_bitnet`**: `Runtime`, `generate` / `prefill` / `batch_generate`, потоковый вывод, кэш LUT-кодов, CLI.
- **Сервисный слой** (`service/`): prefix-KV-кэш, батчевый decode B≤8, bf16-KV, 4-полосный батч B≤4, планировщик `static`/`continuous`/`refill`/`decode-priority`, длинный контекст до S=2048, TTL/tenant-квоты (референсный прототип).
- **Бенчмарк и тесты**: `bench.py`, `lut_bitnet/bench.py`, `tests/` (pytest), `selftest`.

## Точность и скорость (кратко)

- **Точность:** выход совпадает с fp32-эталоном на тех же весах: NLL 8×64 WikiText-2 — `3.25218013` против `3.25218010` (Δ 2.7e-8), top-1 100%; hidden rel L2 ~3–7e-7; ядра `exact_int` бит-в-бит.
- **Decode B=1:** ~71 мс/токен (**14 ток/с**) на 6 потоках Ryzen 5 5500U (Zen2, без AVX-512/VNNI) в парном сравнении с bitnet.cpp (97.5 мс, 10.3 ток/с); на 12 потоках со спиновым пулом в тихом окне до ~59 мс (16.8 ток/с).
- **Prefill:** S=64/128 — ~88–95 ток/с на 6 потоках (147 ток/с в тихом окне на 12); длинный контекст (6 потоков, WikiText-2): S=256 — 96,9 ток/с, S=512 — 85,9, S=1024 — 64,5, S=2048 — 29,2 (KV 301 MiB, RSS до 7,1 ГБ); практично до 512–1024, S=2048 маргинально, S=4096 риск OOM. Подробности — `docs/LONG_CONTEXT.md`.
- **Батч B=8:** до **56 ток/с** суммарно (12 потоков).
- **Память:** ~1.1–1.3 ГБ decode, 1.6–2.1 ГБ prefill/batch; веса читаются mmap, коды LUT ~398 МиБ (decode) / 497 МиБ (prefill).
- **`lm_head` (выходной словарь):** ~18–25 мс (28–38% decode) — упирается в DRAM-полку (~33–35 ГБ/с); точные оптимизации дают <3–5%. Есть экспериментальный lossy-режим `Runtime(lm_head_dtype="int8")` / `LUT_BITNET_LM_HEAD=int8` (int8 weight-only, per-row scale, только `lm_head`): слой ×1.8–2.0, decode ×1.12–1.16, RSS −312 МБ, NLL +0.00155 (+0.048%), argmax 98.4%; по умолчанию остаётся точный BF16. Подробности — `docs/LM_HEAD.md`.
- **Сравнение с bitnet.cpp:** мы быстрее на 6 потоках в decode (×1.37) и prefill (×1.3–1.5) и точнее (bitnet.cpp использует int8-активации: NLL +0.003, top-1 97.0%); на 1 потоке bitnet.cpp быстрее в decode (×1.2). Числа зависят от машины и фоновой нагрузки.

## Практическое применение

Проект не заменяет GPU-инференс и не рассчитан на высоконагруженный чат. Его ниша — **CPU-only, офлайн и приватные сценарии**, где важны детерминизм, отсутствие GPU и умеренная пропускная способность (14–17 ток/с одиночно, 27–33 ток/с на батче из 8 запросов в HTTP-сервере).

### Области применения

- **Приватные и air-gapped контуры:** закрытые сети, госсектор, медицина, промышленность, офлайн-ноутбуки и рабочие станции без GPU; данные и промпты не покидают машину.
- **Пакетная обработка на существующих CPU-серверах:** разметка, фильтрация и обогащение корпусов, черновики, извлечение и переписывание коротких текстов; батчевый HTTP-сервер с prefix-кэшем даёт предсказуемый throughput без GPU-инфраструктуры.
- **Локальные и edge-сценарии на x86-64:** встраиваемые/офисные ПК с AVX2/FMA; после ARM-порта сценарий расширится на устройства без GPU.
- **Исследования и воспроизводимость:** точный FP32-LUT референс для тернарных моделей, проверка QAT/квантования, сравнение с bitnet.cpp, обучение и воспроизводимые замеры NLL/скорости.
- **Демо и пилоты:** быстрый локальный HTTP/SSE-стенд в Docker или из Python-пакета для показа и проверки идей без развёртывания GPU-кластера.

### Примеры

1. **Офлайн-помощник по внутренней документации.** Сервис отвечает на короткие вопросы по базе знаний на CPU-машине в закрытом контуре: `POST /generate` (JSON или SSE) за reverse proxy с TLS/аутентификацией, без обращения к внешним API.
2. **Пакетная разметка и фильтрация текстов.** До 8 одновременных запросов через `server/batched_server.py` с общим системным префиксом в prefix-KV-кэше: классификация/отбор/переписывание фрагментов в офлайн-очереди, где важнее стоимость и приватность, чем секундная задержка.
3. **Извлечение и черновики в закрытом контуре.** Генерация структурированных коротких ответов, резюме и черновиков писем на рабочей станции с 16 ГБ RAM и AVX2/FMA; для сервиса действуют лимиты `max_S=192`/`cap=224`, в runtime — практичный контекст 512–1024 токена.
4. **Воспроизводимый референс для исследований.** `selftest` и `tests/` проверяют бит-точность ядер, prefill/decode, prefix-кэша и батчей; можно измерять NLL на WikiText-2 и сравнивать реализации тернарного инференса на одном CPU.
5. **Учебный стенд и демо.** Запуск BitNet-2B4T на обычном CPU через `lut-bitnet generate`, Docker или HTTP-сервер: наглядно показывает LUT-вычисления, батчинг, KV-кэш и компромиссы «точность/скорость/память».

### Когда не подходит

- Интерактивный чат с высокой нагрузкой и большим числом пользователей — throughput на порядки ниже GPU-решений.
- Длинный контекст: в runtime практично до 512–1024 токенов (2048 маргинально), в сервисе — до 192 токенов промпта / 224 суммарно.
- ARM, GPU, мультимодальность и сэмплирование: сейчас только x86-64 AVX2/FMA, BitNet-2B4T и greedy-декод.
- Публичный интернет без reverse proxy: TLS не встроен, API-ключ опционален, по умолчанию разрешён только loopback.

## Установка (v0.1.3)

Подробно — [docs/INSTALL.md](docs/INSTALL.md), история — [CHANGELOG.md](CHANGELOG.md).

```bash
git clone https://github.com/selimoves/lut-bitnet.git && cd lut-bitnet
python -m pip install -e ".[dev]"   # пакет + команда lut-bitnet
python build.py                      # C-ядро -> build/bitnet_lut.{dll,so}
lut-bitnet --help
```

Docker: `docker build -t lut-bitnet .` (модель монтируется, см. `docs/INSTALL.md` и раздел Docker ниже).

## Требования

- **ОС:** Windows 10/11 (MSYS2 UCRT64 GCC, `.dll`) и Linux x86-64 (GCC + OpenMP, `.so`), включая сервисный слой `service/` (`.so`); проверено в Windows и в Ubuntu 24.04 (Docker; `service selftest` fp32 и bf16 с весами — `ALL_OK`, exit code 0). В CI веса модели (~1.2 ГБ) не скачиваются, поэтому там проверяются только безвесовые тесты и сборка `.so`, без запуска `service selftest`.
- **Компилятор:** GCC (MSYS2 UCRT64 15.2 или системный gcc) или `CC=...`; x86-64 с AVX2/FMA. Целевая архитектура задаётся `LUT_BITNET_MARCH` (по умолчанию `native`; в Docker-образе — `x86-64-v3`, т.е. AVX2/FMA/BM2).
- **Python:** 3.10+, `numpy`; `tokenizers<1` (для текстовых промптов; на `tokenizers>=1.0` API `Tokenizer.encode` изменился — рантайм выдаст понятную ошибку), `pyarrow` (опционально, WikiText-2 для бенчмарка), `torch` (только для медленного эталонного теста).
- **Железо:** 16 ГБ RAM; 6–12 потоков; GPU не требуется.

## Быстрый старт

```bat
:: 0. зависимости (Linux: python3 -m pip install --break-system-packages -r requirements.txt)
python -m pip install "numpy" "tokenizers<1" pytest

:: 1. веса и токенизатор (~1.2 ГБ, в models/_cache/bitnet-2b4t, не коммитятся)
python scripts\download_model.py

:: 2. собрать C-ядро -> build\bitnet_lut.dll
python build.py

:: 3. собрать LUT-кэши кодов (если ещё нет; ~13–18 с на режим)
python -m lut_bitnet build-cache --what decode_full,prefill_full

:: 4. генерация (по умолчанию 6 потоков, жадный декод, BOS добавляется)
python -m lut_bitnet generate "The capital of France is" -n 32 -t 6

:: 5. самопроверка (ядра, бит-точность, эталон torch ~25 с, smoke)
python -m lut_bitnet selftest

:: 6. бенчмарк (JSON + CSV)
python bench.py
```

Другой каталог модели: `--model-dir PATH` или переменная `LUT_BITNET_MODEL_DIR`.
Путь к DLL: `LUT_BITNET_DLL` или `LutDLL(path)`.

### CLI

```
python -m lut_bitnet generate "prompt" -n 32 -t 6 [--no-echo] [--quiet] [--json] [--compiled] [--no-bos]
python -m lut_bitnet prefill "prompt" [-t 6]
python -m lut_bitnet bench --quick
python -m lut_bitnet selftest
python -m lut_bitnet build-cache [--what decode_full,prefill_full,decode_comp,prefill_comp] [--force]
python -m lut_bitnet info
```

### Python API

```python
from lut_bitnet import Runtime

with Runtime(threads=6) as rt:
    res = rt.generate("The capital of France is", max_new_tokens=16)
    print(res.text, res.ms_per_token, res.stop_reason)

    # потоковый вывод
    for piece in rt.generate_stream("Once upon a time", max_new_tokens=16):
        print(piece.text, end="", flush=True)

    # одинаковые по длине промпты можно декодировать батчем B<=8
    outs = rt.batch_generate(["Prompt A ...", "Prompt B ..."], max_new_tokens=8)
```

## Сервисный прототип (`service/`)

Референсный серверный слой для BitNet-2B4T: KV-пул на слоты, prefix-KV-кэш (блоки 16, blake2b-цепочка, LRU, wall-TTL, tenant-квоты), prefill с произвольной позиции, батчевый decode B≤8 с разными позициями, планировщик static/continuous.

```bat
python service\service.py selftest --threads 6
python service\service.py prefix --threads 6
python service\service.py bench --threads 6
```

- Всё бит-в-бит: offset=0 == полный prefill, chunked == full, prefix-кэш == полный prefill, B=8 с разными длинами == B=1, greedy 8/8.
- Prefix-кэш: P=32/R=16 — 46.9% prefill-токенов и 36–40% времени; P=48 — 56.2%/45–52%.
- Батч B=8 даёт ×1.8–2.2 throughput к B=1 (13–16 ток/с на R16 при 6–12 потоках).
- **Планировщик:** классический continuous batching хуже static по throughput/makespan на 2–15% (b8-LUT всегда считает 8 полос, интерливинг добавляет шаги). Но политика **`refill`** (prefill отдельными decode-свободными шагами + полный промпт + немедленный refill освободившегося слота, порядок `longest`/LPT по `max_new_tokens`) даёт **+7…+20% throughput** к static при R>B и обычно лучший/не худший TTFT (R16 B8 cached P32 12t: 12,50→15,03 ток/с, TTFT p50 11,9→9,8 с; R16 B4: +13%; R8 B4: +14%); при R≤B выгоднее static. Подробности — `service/SCHEDULER.md`, флаги `--policy static|continuous|refill|decode-priority`, `--chunk-size`, `--admit-order`.
- TTL/tenant: KV BitNet — 0.1536 МБ/токен (блок 16 = 2.46 МБ); TTL 300 с снижает пик памяти в ~1.3–2 раза на трассах при потере skipped 0.01–0.81 п.п. (полные числа — в исследовательском отчёте). Симуляция политик в этот репозиторий не переносилась.
- **bf16-KV (опция):** `--kv-dtype bf16` (или `SvcEngine(kv_dtype="bf16")`) хранит K/V как bf16 `uint16`: KV 0.1536→**0.0768 МБ/токен**, пул 262.5→131.25 МиБ, RSS −131 МБ; на 8×64 WikiText-2 PPL 32.056→32.046 (−0.03%), argmax 504/504, greedy 72/72; скорость на паритете (±5%). bf16 не бит-в-бит с fp32; подробности — `service/BF16_KV.md`. По умолчанию остаётся fp32.
- **4-полосный батч (B≤4):** `bitnet_svc_batch_decode` использует 4-lane LUT для B≤4 и 8-lane для B=5..8; бит-в-бит с прежним путём; ускорение шага ~1.03–1.12× (основной выигрыш съедает `lm_head`/нормы/барьеры); continuous всё ещё хуже static на 1–18% из-за +25–35% шагов интерливинга. Подробности — `service/LANES.md` (`service/test_lanes.py`).

## HTTP-сервис (`server/`)

Минимальный HTTP-сервер на стандартной библиотеке Python (`ThreadingHTTPServer`) с потоковой SSE-генерацией; подробности и примеры — в `server/README.md`.

```bat
python server\http_server.py --host 127.0.0.1 --port 8000 --threads 6

curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/generate -H "Content-Type: application/json" ^
  -d "{\"prompt\":\"The capital of France is\",\"max_new_tokens\":16,\"stream\":false}"
```

- `GET /health`, `POST /generate` (`stream: false` → JSON, `stream: true` → SSE `token`/`done`/`error`).
- Один воркер, один `Runtime`, запросы сериализуются блокировкой (health отвечает и во время генерации); только greedy.
- **Безопасность:** `POST /generate` до чтения тела требует `Content-Type: application/json` (иначе `415`), проверяет `Host` и (если есть) `Origin` по `--allow-host` (по умолчанию `localhost,127.0.0.1,::1`, иначе `403`) и при заданном `--api-key`/`LUT_BITNET_API_KEY` — `Authorization: Bearer <key>` или `X-API-Key: <key>` (иначе `401`); `GET /health` открыт. `--max-connections` (по умолчанию 64) ограничивает одновременные соединения (`503` сверх лимита). TLS нет, CORS-заголовки не отдаются; по умолчанию ключ не требуется — наружу только за reverse proxy с TLS и аутентификацией.
- Тесты: `python -m pytest server/test_http.py -q` (mock-тесты без модели + реальные, если есть веса).
- **Батчевый вариант — `server/batched_server.py`:** очередь → воркер собирает до 8 запросов (`--batch-size`, `--max-wait-ms`) → `run_schedule_svc` с политикой `refill` (`chunk_size=0`, `admit_order=longest`) + prefix-KV-кэш; JSON и **SSE** (`stream=true`: события `token`/`done`/`error` по мере генерации, обрыв клиента не ломает батч), лимиты `max_S=192`/`cap=224`, очередь 64, `--queue-timeout-ms` (таймаут ожидания в очереди для `stream=false`, по умолчанию 0 = выключено), те же `--api-key`/`--allow-host`/`--max-connections`. На 8 одновременных запросах: throughput **×4.9–7.2** к последовательному серверу (27–33 против 5–6 ток/с на 6–12 потоках с prefix), TTFT p50 0,9–1,3 с против 10–17 с (batched SSE: TTFT p50 0,99 с против 7,44 с у single-worker SSE). Подробности/замеры — `server/BATCHED.md`, тесты — `python -m pytest server/test_batched.py server/test_batched_stream.py -q`.

## Docker

```bash
docker build -t lut-bitnet .
docker run --rm -v /path/to/bitnet-2b4t:/model:ro \
  -e LUT_BITNET_MODEL_DIR=/model -e LUT_BITNET_CACHE_DIR=/tmp/cache lut-bitnet \
  python3 -m lut_bitnet generate "The capital of France is" -n 16 -t 6
```

`Dockerfile` (Ubuntu 24.04 + gcc + python3 + numpy + `tokenizers<1`) собирает ядро и сервис с `LUT_BITNET_MARCH=x86-64-v3` (требуется CPU с AVX2/FMA), без `ENTRYPOINT` и с `CMD ["bash"]` (команду запуска передавайте аргументами `docker run`); модель в образ не входит (монтируется только для чтения, LUT-кэши пишутся в `/tmp/cache` через `LUT_BITNET_CACHE_DIR`). Без `pyarrow` сервисный `selftest`/`prefix` используют встроенный fallback-текст вместо WikiText-2. В CI (`docker-linux`) проверяются только сборка образа и `--help` для пакета и сервиса: `service selftest` с весами в CI не запускается, т.к. модель (~1.2 ГБ) не скачивается; безвесовой smoke — сборка `.so`, загрузка через `ctypes` и `--help`. `.dockerignore` исключает из контекста сборки `models/`, `data/`, `*.safetensors`, `*.bin`, `build/`, `dist/` и `*.egg-info/`.

## Структура

```
lut-bitnet/
  build.py, build.bat           сборка C-ядра -> build/bitnet_lut.dll
  bench.py                      обёртка бенчмарка
  lut_bitnet/                   Python-пакет (engine, CLI, model, selftest, bench, csrc)
  service/                      сервисный прототип (service.py, compat.py, bitnet_service.c)
  server/                       HTTP/SSE-сервер поверх Runtime (http_server.py, тесты, README)
  scripts/download_model.py     загрузка весов/токенизатора с Hugging Face
  tests/                        pytest-тесты (часть работает без весов: kernel_exact_int, service_contract, cache_dir; остальные требуют веса)
  LICENSE                       MIT (наш код)
```

## Ограничения

- Ядро и сервис: Windows и Linux x86-64; ARM/GPU-порты не сделаны. Фактический прогон (Windows 11, 30.12.2026, с весами): `pytest tests` — 32 passed (0 skipped); `server/test_http.py` + `server/test_batched.py` + `server/test_batched_stream.py` — 46 passed (35 mock + 11 real). Linux (Ubuntu 24.04/Docker) проверялся ранее: `.so`, `service selftest` fp32/bf16 — `ALL_OK`; полный Linux-прогон после Block 3–4 не повторялся.
- Только архитектура BitNet-2B4T и формат весов HF safetensors (U8 packed ternary + BF16 scale); другие модели не поддерживаются.
- «Точность» — относительно fp32-эталона на тех же деквантованных весах, а не относительно оригинального BF16-инференса HF.
- Скорость измерена на Ryzen 5 5500U (6C/12T, AVX2/FMA, без AVX-512/VNNI); на другом железе и под фоновой нагрузкой числа меняются. Дефолт — 6 потоков: 12 спин-потоков под сильным фоном дают хвосты.
- Сервисный слой — референсный прототип: нет preemption/paged KV и отмены запроса, уже взятого в батч; HTTP-серверы (`server/`) — только greedy, без TLS, API-ключ опционален, чужие `Host`/`Origin` отклоняются.
- Пул потоков (C spin-pool) общий на путь DLL и освобождается только при закрытии последнего активного `Runtime`; повторное использование закрытого `Runtime` бросает `RuntimeError("Runtime is closed")`.
- Веса модели не входят в репозиторий; их лицензия — лицензия модели BitNet-2B4T. Код `bitnet.cpp` не включён.

## Дорожная карта

- Сделано: Linux x86-64 порт ядра и сервиса + CI/Docker, HTTP/SSE-сервер и батчевый HTTP-сервер, bf16-KV, 4-полосный батч B≤4, политика `refill`, длинный контекст до S=2048, упаковка v0.1.0 (`pip install -e .`, Docker), исследование `lm_head` (DRAM-bound; опциональный int8-режим), hardening и релиз v0.1.1 (аудит, HTTP-защита/очередь, `LUT_BITNET_CACHE_DIR`, C-хвосты/пул/lifecycle).
- Осталось: ARM/GPU-порты, GPU-ready QAT SmolLM2-135M → ternary и валидация сертифицированного слоя на GPU/ARM (скрипты — в исследовательском репозитории).

## Лицензия

Наш код — MIT (см. `LICENSE`). Модель BitNet-2B4T и её веса распространяются отдельно (см. карточку модели на Hugging Face).
