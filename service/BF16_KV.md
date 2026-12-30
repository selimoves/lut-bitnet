# bf16 KV-кэш в сервисном слое lut-bitnet

Опциональный bf16 KV-кэш (по умолчанию **fp32**, поведение и бит-в-бит результаты не изменились).
BF16 хранит K/V как `uint16` (биты bf16, упаковка RNE), а внимание читает их напрямую и
конвертирует в fp32-регистры AVX2 (`_mm256_cvtepu16_epi32` + сдвиг), без промежуточного
fp32-буфера. Экономия — ровно 2× по KV-пулу и payload'ам prefix-кэша.

## Как включить

CLI (флаг `--kv-dtype`, значения `fp32|bf16`, по умолчанию `fp32`):

```powershell
$env:LUT_BITNET_MODEL_DIR = 'D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t'
python service/service.py build
python service/service.py selftest --threads 6 --kv-dtype fp32   # ALL_OK, как раньше
python service/service.py selftest --threads 6 --kv-dtype bf16   # ALL_OK
python service/service.py prefix   --threads 6 --kv-dtype bf16
python service/service.py bench    --threads 6 --kv-dtype bf16
```

Python API:

```python
from service import service as sv
eng = sv.SvcEngine(kv_dtype="bf16")            # или "fp32" (default)
eng.prefill(slot, ids, offset, nthreads)       # тот же API
eng.decode_batch(slots, positions, tokens, nthreads)
cache = sv.PrefixKVCache(bytes_per_block=eng.kv_bytes_per_block, capacity_blocks=64)
b1 = sv.B1FastStream(eng, slot=0)              # поддерживает оба dtype
```

Константы/хелперы: `KV_BYTES_PER_TOKEN(_BF16)` (153 600 / 76 800 B),
`KV_BYTES_PER_BLOCK(_BF16)` (2 457 600 / 1 228 800 B),
`kv_bytes_per_token(dtype)`, `kv_bytes_per_block(dtype)`,
`bf16_pack_np(f32)` / `bf16_unpack_np(u16)` (numpy RNE, совпадает с C).

## API C (service/bitnet_service.c)

- `bitnet_svc_prefill_kv_bf16(...)` — те же аргументы, что `bitnet_svc_prefill_kv`, но
  `kc_layers`/`vc_layers` указывают на `[cap][n_kv*head_dim] uint16` (bf16 bits).
- `bitnet_svc_batch_decode_bf16(...)` — аналог `bitnet_svc_batch_decode` для bf16 KV.
- `bitnet_svc_decode_step_pool_bf16(...)` — B=1 decode-mode pool шаг
  (`B1FastStream` в bf16), читает bf16 KV из `layers[li].kcache/vcache`.
- fp32-функции (`bitnet_svc_prefill_kv`, `bitnet_svc_batch_decode`,
  `bitnet_decode_step_pool`) не изменены по арифметике; в реализации добавлена только
  ветка `kv_bf16`.

Формат KV: `[n_slots][n_layers][2][cap][640]`, dtype `float32` для fp32 или `uint16`
для bf16. Упаковка: `u32 += 0x7FFF + ((u32 >> 16) & 1); out = u32 >> 16`
(round-to-nearest-even, как в `round_bf16_row` ядра). Распаковка точная: `u16 << 16`.

## Тесты (`service/test_bf16.py`)

```powershell
python service/test_bf16.py --what pack       # быстрые unit-проверки
python service/test_bf16.py --what all --threads 6   # + точность/память/скорость -> service/bf16_results.json
```

- RNE pack/unpack: tie-to-even в обе стороны, отрицательные, денормалы, inf;
  round-trip идемпотентен, max relative error ≤ 2^-8.
- C-упаковка == numpy RNE: слой 0 K/V после fp32 prefill, упакованный `bf16_pack_np`,
  бит-в-бит равен K/V слоя 0 после bf16 prefill.
- selftest (`--kv-dtype bf16`): chunked (2×64 vs 128), prefix cache P=16/32/48,
  B=8 varlen vs single, continuous chunk32+prefix vs single — все бит-в-бит
  (одинаковый bf16 KV даёт одинаковый выход); B1FastStream greedy-совпадение 3/3.
- `all_ok` включает `f_fast_b1_vs_mode1_greedy["all_equal"]`, все булевы значения
  `g_prefix_cache_unit` и `h_bf16_unit` (включая `kv_and_prefix_memory_exactly_2x`);
  `selftest` возвращает exit code 0 при `ALL_OK: True` и 1 иначе. Упоминания `assert`
  в `check_cache_unit`/`check_bf16_unit` заменены явными проверками (работают под `python -O`).
- selftest (`--kv-dtype fp32`): все прежние проверки бит-в-бит, `ALL_OK: True`.

## Результаты (30.12.2026, 6 потоков)

Точность bf16 vs fp32 (BitNet-2B4T, `service/test_bf16.py --threads 6`):

| Метрика | Значение |
|---|---|
| Greedy-последовательности, 6 промптов × G=12 | **6/6 идентичны**, 72/72 токенов, argmax 72/72 |
| Logits на prefill+decode: max abs / max rel | 0.0689 / 0.00356 |
| Hidden (prefill): max abs / max rel | 214.1 / 0.00116 |
| NLL 8×64 WikiText-2 valid (504 токена, teacher forcing) | fp32 3.46750 → bf16 3.46717; PPL 32.056 → 32.046 (**−0.033%**) |
| Max abs разница NLL на токен / argmax | 0.0220 / 504 из 504 |

Память (свежий процесс на dtype, KV-пул 8 слотов × cap 224):

| | fp32 | bf16 |
|---|---|---|
| KV на токен / блок 16 | 153 600 B / 2 457 600 B | 76 800 B / 1 228 800 B |
| KV-пул | 275 251 200 B (262.5 MiB) | 137 625 600 B (131.25 MiB) |
| RSS после commit KV-пула | 799.1 MB | 667.9 MB (−131.2 MB) |
| RSS peak после prefill 64 | 1603.3 MB | 1472.0 MB (−131.3 MB) |

Скорость (парные чередующиеся замеры, 4 реп., 6 потоков; два прогона):

| Операция | fp32 | bf16 | bf16/fp32 |
|---|---|---|---|
| prefill S=128 | 1787 / 1644 ms | 1770 / 1667 ms | 0.99 / 1.01 |
| decode B=1 (8 шагов, ~pos 128) | 207 / 192 ms/шаг | 197 / 202 ms/шаг | 0.95 / 1.05 |
| decode B=8 (8 шагов, prompt 48–96) | 219 / 214 ms/шаг | 211 / 208 ms/шаг | 0.96 / 0.97 |

Вывод: скорость на паритете в пределах шума (~±5% на этом хосте); отдельного fp32-буфера
для конверсии нет — bf16 читается и конвертируется в регистрах внутри attention, поэтому
замедления из-за конверсии не наблюдается. Разброс между прогонами связан с нагрузкой хоста.

## Ограничения

- bf16 KV **не бит-в-бит** с fp32 (это другой численный режим): на близких к равенству
  логитах greedy-токены теоретически могут разойтись; self-consistency (bf16 prefill vs
  chunked/prefix/batch) бит-в-бит.
- `PrefixKVCache` хранит payload'ы того же dtype, что и движок: `copy_blocks_in`
  проверяет dtype/shape; при bf16 передавайте `bytes_per_block=eng.kv_bytes_per_block`
  (1 228 800 B для блока 16) и не смешивайте payload'ы fp32 и bf16 в одном процессе/кэше.
- В `bf16` полезная нагрузка attention — bf16-точность K/V; скрытые состояния, residual,
  нормы, LUT и lm_head остаются fp32 (кроме штатного bf16 lm_head).
- `service/raw/wiki_stream.npy` и `service/results.json` — кэши/артефакты selftest;
  `test_bf16.py` для NLL сам читает WikiText-2 valid parquet (`LUT_BITNET_WIKI_VALID`,
  затем `../ai-research/data/wikitext2/raw/valid.parquet`).
