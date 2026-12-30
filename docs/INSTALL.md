# Установка lut-bitnet v0.1.3

## Требования

- **ОС:** Windows 10/11 или Linux x86-64. ARM/GPU не поддерживаются.
- **CPU:** x86-64 с AVX2/FMA (сборка идёт с `-march=native`; целевую архитектуру можно задать `LUT_BITNET_MARCH`, в Docker-образе — `x86-64-v3`, т.е. AVX2/FMA/BM2), 16 ГБ RAM рекомендуется.
- **Python:** 3.10+; `numpy>=1.24`, `tokenizers<1` (ставится как зависимость пакета).
  `tokenizers>=1.0` не подходит: API `Tokenizer.encode` изменился, рантайм выдаст ошибку.
- **Компилятор C:**
  - Windows: MSYS2 UCRT64 GCC (`pacman -S mingw-w64-ucrt-x86_64-gcc`), `C:\msys64\ucrt64\bin\gcc.exe` находится автоматически или задаётся `CC=...`.
  - Linux (Ubuntu/Debian): `sudo apt-get install -y gcc`.
- **Модель:** веса BitNet-2B4T (~1.2 ГБ) в репозиторий не входят и скачиваются отдельно.

## Установка из клона (рекомендуется)

```bash
git clone https://github.com/selimoves/lut-bitnet.git
cd lut-bitnet
python -m pip install -e ".[dev]"   # пакет + pytest; можно без ".[dev]"
python build.py                      # C-ядро -> build/bitnet_lut.{dll,so}
```

`pip install -e .` ставит пакет в editable-режиме и консольную команду `lut-bitnet`.
Исходники C (`lut_bitnet/csrc/*.c,*.h`) входят в пакет как package-data, но библиотека
не собирается при `pip install` — её нужно собрать один раз командой `python build.py`
из корня клона. Ядро ищется в `build/bitnet_lut.{dll,so}` рядом с пакетом
(для editable-установки это `<клон>/build/`) или по пути из `LUT_BITNET_DLL`.

Если `setuptools` в окружении старый (<61) и нет доступа в сеть для build isolation,
обновите его: `python -m pip install -U "setuptools>=61"`.

### Установка не в editable-режиме

```bash
python -m pip wheel . --no-deps -w dist
python -m pip install dist/lut_bitnet-0.1.3-py3-none-any.whl
```

В wheel нет `build.py`, а `build/` не попадает в `site-packages`, поэтому библиотеку
собирают из клона (`python build.py`) и указывают на неё переменной окружения
`LUT_BITNET_DLL=/path/to/lut-bitnet/build/bitnet_lut.so` (или `.dll`).
Внутри wheel исходники C лежат в `site-packages/lut_bitnet/csrc/`.

## Docker

```bash
docker build -t lut-bitnet .
docker run --rm -v /path/to/bitnet-2b4t:/model:ro \
  -e LUT_BITNET_MODEL_DIR=/model -e LUT_BITNET_CACHE_DIR=/tmp/cache lut-bitnet \
  python3 -m lut_bitnet generate "The capital of France is" -n 16 -t 6
```

`Dockerfile` (Ubuntu 24.04 + gcc + python3 + numpy + `tokenizers<1`) собирает ядро и сервис с
`LUT_BITNET_MARCH=x86-64-v3` (нужен CPU с AVX2/FMA), без `ENTRYPOINT` и с `CMD ["bash"]`
(команду запуска передавайте аргументами `docker run`); модель в образ не входит — монтируется
только для чтения в `/model`, кэши (`lut_codes/`, `lm_head_int8.bin`) пишутся в `/tmp/cache`.
На Linux зависимости ставятся через `python3 -m pip`. `.dockerignore` исключает из контекста
сборки `models/`, `data/`, `*.safetensors`, `*.bin`, `build/`, `dist/` и `*.egg-info/`. В CI
`service selftest` с весами не запускается (модель ~1.2 ГБ не скачивается): безвесовой smoke —
сборка `.so`, загрузка через `ctypes` и `--help` для пакета и сервиса.

Вне Docker `LUT_BITNET_MARCH` действует и на `python build.py`, и на `service/service.py build`
(по умолчанию `native`). Для HTTP-серверов `server/http_server.py` и `server/batched_server.py`:

```bash
python server/http_server.py --host 127.0.0.1 --port 8000 --threads 6
# опционально: --api-key <key> (или env LUT_BITNET_API_KEY), --allow-host host1,host2, --max-connections 64
```

`POST /generate` требует `Content-Type: application/json` и проверяет `Host`/`Origin`
(`--allow-host`, по умолчанию loopback); без `--api-key` аутентификации нет, TLS нет — наружу
только через reverse proxy. Подробности — `server/README.md`, `server/BATCHED.md`.

## Загрузка модели

```bash
python scripts/download_model.py                    # -> models/_cache/bitnet-2b4t
# или в свой каталог:
python scripts/download_model.py --out /path/to/bitnet-2b4t
```

Затем соберите LUT-кэши кодов (если их ещё нет; ~13–18 с на режим):

```bash
python -m lut_bitnet build-cache --model-dir /path/to/bitnet-2b4t --what decode_full,prefill_full
```

Другой каталог модели задаётся `--model-dir PATH` или переменной `LUT_BITNET_MODEL_DIR`.

По умолчанию LUT-кэши (`lut_codes/`) и кэш int8 `lm_head` (`lm_head_int8.bin`) пишутся в
каталог модели. Для модели, смонтированной только для чтения (например, `-v ...:/model:ro`),
задайте записываемый каталог кэшей переменной `LUT_BITNET_CACHE_DIR`:

```bash
LUT_BITNET_CACHE_DIR=/tmp/cache python -m lut_bitnet generate "The capital of France is" -n 8
```

Тогда кэши создаются в `$LUT_BITNET_CACHE_DIR/lut_codes/` и
`$LUT_BITNET_CACHE_DIR/lm_head_int8.bin`, а каталог модели не изменяется. Предварительный
`build-cache` не обязателен: в каталоге модели достаточно `model.safetensors` и
`tokenizer.json`, недостающие коды соберутся в `LUT_BITNET_CACHE_DIR` при первом запуске.
Без этой переменной пути кэшей остаются прежними (внутри каталога модели).

## Проверка и первый запуск

```bash
lut-bitnet --help
python -m lut_bitnet --help
lut-bitnet info                                     # версия, путь к DLL, модель, кэши
python -m lut_bitnet selftest --model-dir /path/to/bitnet-2b4t
lut-bitnet generate "The capital of France is" -n 32 -t 6
```

Без модели и собранной DLL:

- `lut-bitnet --help` и `lut-bitnet --version` работают всегда;
- `info`, `generate`, `prefill`, `selftest`, `build-cache` требуют собранное ядро `build/bitnet_lut.{dll,so}` (или `LUT_BITNET_DLL`); без ядра CLI печатает подсказку и возвращает код 2;
- `generate`/`prefill`/`selftest`/`build-cache` дополнительно требуют модель; `info` работает без модели (показывает `model_dir_exists` и нули кэшей).

## Ограничения

- Пакет pure-Python + исходники C: сборка нативной библиотеки — отдельный шаг `python build.py` (нужен gcc).
- `tokenizers<1` обязателен; `tokenizers>=1.0` не поддерживается.
- Веса модели не входят в пакет; поддерживается только архитектура BitNet-2B4T.
- Microsoft Visual C++ не поддерживается; на Windows нужен MSYS2 UCRT64 GCC.
- `pyarrow` (WikiText-2 для бенчмарка) и `torch` (медленный fp32-эталон в `selftest`) — опциональны.
