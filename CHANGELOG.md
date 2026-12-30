# Changelog

## v0.1.0 — 30.12.2026

Первый релиз: установка как Python-пакет (`pyproject.toml`, entry point `lut-bitnet`).

- **C-ядро** (`lut_bitnet/csrc/bitnet_lut.c`): AVX2/FMA + OpenMP + спиновый пул, тернарные LUT-матрицы (k5/T8 decode, k4/T4 prefill/batch), fused-шаг на 30 слоёв, BF16 `lm_head`; Windows (MSYS2 UCRT64, `.dll`) и Linux x86-64 (`.so`).
- **Python-пакет `lut_bitnet`**: `Runtime`, `generate`/`prefill`/`batch_generate`, потоковый вывод, кэш LUT-кодов, `selftest`, `bench`, CLI `python -m lut_bitnet` и `lut-bitnet`.
- **Сервисный слой** (`service/`): prefix-KV-кэш, батчевый decode B≤8, 4-полосный батч B≤4, bf16-KV (опция), политика планировщика `refill`, непрерывный/статический batching, длинный контекст до S=2048.
- **HTTP/SSE-сервер** (`server/`): `GET /health`, `POST /generate` (JSON и SSE), только стандартная библиотека; батчевый сервер `batched_server.py` (очередь → `refill` + prefix-кэш, JSON и real-time SSE, до ×4.9–7.2 throughput на 8 одновременных запросах).
- **`lm_head`**: исследование DRAM-bound (~18–25 мс, 28–38% decode); опциональный lossy int8 weight-only режим (`Runtime(lm_head_dtype="int8")` / `LUT_BITNET_LM_HEAD=int8`): слой ×1.8–2.0, decode ×1.12–1.16, NLL +0.00155, argmax 98.4% (`docs/LM_HEAD.md`).
- **Инфраструктура**: `Dockerfile` (Ubuntu 24.04), CI (Windows + Linux + packaging), `pyproject.toml`/entry point `lut-bitnet`, `docs/INSTALL.md`, `docs/LONG_CONTEXT.md`.
