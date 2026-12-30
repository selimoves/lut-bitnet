# Длинный контекст и prefill > 128 в `lut_bitnet`

Дата: 30.12.2026. Окружение: Windows, Python 3.10, gcc 15.2 (MSYS2 UCRT64),
кэши `decode_full` + `prefill_full`, `compiled=False`, `threads=6` (12 логических ядер).
Токены промпта — реальный поток WikiText-2 valid (`free_lunch_round10/02_raw/wiki_stream.npy`,
BitNet-токенизация). Модель/кэши: `LUT_BITNET_MODEL_DIR=D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t`.

## Что проверено в коде

- `Runtime._get_prefill_engine`: `cap = min(MAX_POS, max(160, S))`, `PrefillEngineC` растёт под S
  (не ограничен 128/160); `Runtime(max_len=...)` влияет только на KV decode/batch-движков и не
  ограничивает prefill.
- C prefill (`bitnet_prefill_step`, `prefill_b8_group`): нет фиксированных буферов на S ≤ 128 —
  `xv` считается из `nchunks * blk_total * k * 8`, `ytmp` из `max_rows`, `relu_tmp` из `inter`,
  `sc` из `S` (на поток), `yout` растут через `lut_group_reserve(g, S)`.
- C decode (`attn_decode_serial`/`attn_heads_range`, `bitnet_decode_step_pool`,
  `bitnet_batch_decode_step*`): `scores/probs` (`sc`/`pr`) размером `L = pos+1`, `attn_scratch`
  `2*(max_len+2)` fp32, KV `[max_len, 5*128]` — фиксированного лимита 128 нет.
- `MAX_POS = 4096` проверяется в `FastEngineC`, `PrefillEngineC`, `BatchEngineC` и в `Runtime`
  (`generate`/`prefill`/`batch_generate` дают `ValueError` при превышении).
- Таблицы RoPE (`rope_tables(max_len/max_S)`) строятся под фактическую ёмкость; для decode/батча
  указатель сдвигается на `pos * HEAD_DIM * 4`.
- `attn_heads_range` корректно работает с `L > 128` (см. численные сверки ниже), а также с
  `head_dim % 8 != 0`: векторные циклы (dot и накопление values) ограничены `d + 8 <= hd`,
  остаток считается скалярным хвостом (без записи за пределы `head_dim`).
- `Runtime.close()` очищает движки/модели и освобождает C-хэндлы; после close любой вызов
  (`encode`/`generate`/`prefill`/`batch_generate`, включая stream-генератор) бросает
  `RuntimeError("Runtime is closed")`. C spin-пул общий на путь DLL и освобождается только
  при закрытии последнего активного `LutDLL` для этого пути.

Найденные мелкие шероховатости (исправлены): `Runtime.__init__` не валидировал `max_len`
(теперь `1..MAX_POS`, ValueError до загрузки модели), в docstring `Runtime` было указано
`max_len=256` при фактическом default 128. Функциональных багов длинного контекста в C/runtime
не обнаружено.

## Замеры (S = длина промпта, 6 потоков)

Prefill — `Runtime.prefill(ids[:S])` с `do_lm_head=True` (k4/T4, 30 слоёв + final norm + bf16
lm_head), один прогон; детерминизм проверен повторным прогоном (bit-exact). Decode — 4 подряд
`FastEngineC.step_fused(pos=S..S+3, do_lm_head=True)` (k5/T8 + lm_head) на контексте длины S
(KV инициализирована нулями, кроме pos=0 — это замер времени ядра на позиции S, не качество
текста). KV — фактический объём `kcache+vcache` движка при `max_len=S+8`.
RSS — working set процесса после prefill / пик процесса (включает обе модели кодов, mmap
весов/embedding и буферы prefill).

| S | prefill, мс | prefill, мс/ток | prefill, ток/с | decode при pos=S, мс/ток | KV, MiB | RSS после prefill / пик, MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1349 | 10.54 | 94.9 | 78.1 | 19.9 | 2296 / 2316 |
| 256 | 2642 | 10.32 | 96.9 | 80.9 | 38.7 | 2299 / 2338 |
| 512 | 5962 | 11.64 | 85.9 | 103.9 | 76.2 | 2987 / 3063 |
| 1024 | 15883 | 15.51 | 64.5 | 168.6 | 151.2 | 4362 / 4512 |
| 2048 | 70151 | 34.25 | 29.2 | 345.1 | 301.2 | 6010 / 7120 |

Все прогоны (`S=128/256/512/1024/2048`): hidden и logits конечны, повтор bit-exact, argmax
стабилен (311 / 23 / 662 / 15379 / 4249). Дополнительно `S=131` и `S=257` (хвост не кратен 8):
finite, детерминизм, `threads=6` vs `threads=1` bit-exact по hidden и logits.

### Кросс-проверки корректности

- **Причинность/хвост:** `prefill(ids[:256]).hidden[:128]` и `prefill(ids[:257]).hidden[:128]`
  bit-exact равны `prefill(ids[:128]).hidden` (max abs = 0.0). Добавленные токены не меняют
  ранние скрытые состояния, padding-полосы не протекают.
- **Prefill (k4/T4) vs decode-цикл (k5/T8), один и тот же промпт:**
  - S=128: hidden rel L2 `3.2e-7`, logits rel L2 `8.0e-7`, max abs logits `1.3e-5`, argmax
    совпадает (311), top-5 set совпадает.
  - S=256: hidden rel L2 `2.9e-7`, logits rel L2 `9.7e-6`, max abs logits `8.2e-5`, argmax
    совпадает (23), top-5 set совпадает.
  - Decode-цикл из S токенов (S−1 шагов без lm_head + последний с lm_head): S=128 — 19.7 с
    (153.8 мс/ток на коротком контексте), S=256 — 30.4 с (118.9 мс/ток) — это цена
    «prefill через decode» в `Runtime.generate`.
- **fp32 torch-эталон (плотные деквантованные веса), одно окно S=256** (`selftest.torch_ref_logits`,
  6 потоков, 58.6 с): hidden last rel L2 `2.6e-7`, logits rel L2 `1.67e-3` (< 5e-3), max abs
  logits `0.060`, argmax совпадает (23), top-5 set и порядок совпадают.

## Память

- **KV fp32 (decode B=1):** 30 слоёв × 2 (K,V) × `max_len` × 5 × 128 × 4 Б =
  **153 600 Б/токен = 0.1465 MiB/токен** (0.1536 МБ decimal). 1024 → 150 MiB, 2048 → 300 MiB,
  4096 → 600 MiB. `BatchEngineC` — тот же объём на каждую из `Bmax=8` последовательностей
  (до 2.4 GiB при `max_len=4096`).
- **Буферы prefill (`LutGroup.yout`, `prefill_full`):** на слой на токен qkv 3840 + o 2560 +
  gate/up 13 824 + down 2560 = 22 784 fp32 → ×30 слоёв × 4 Б = **2.734 МБ/токен (2.61 MiB/токен)**.
  S=512 → 1.34 GiB, 1024 → 2.67 GiB, 2048 → 5.34 GiB, 4096 → 10.7 GiB. Плюс активации
  `h/x/xff/attn_out` (~0.056 MiB/токен) и `xv` (~0.026 MiB/токен). Буферы растут монотонно
  (`s_cap`) и **не сжимаются** после prefill; общий prefill-модельный объект используется и
  `PrefillEngineC`, и `BatchEngineC`. `prefill_comp` по размеру кэша лишь на ~4% меньше
  `prefill_full`, так что оценка памяти та же; `compiled=True` на длинном контексте не мерился.
- База процесса: ~1.5–2.3 GiB (кэши кодов ~0.9 GiB, mmap весов и embedding ~1.18 GiB, Python).
- В C `xalloc()` при неудаче аллокации делает `exit(1)`: при S=4096 и нехватке RAM процесс
  завершится аварийно, а не исключением Python.

## Что не проверено

- **S=4096:** оценка ~10.7 GiB только под `yout` + 0.6 GiB KV + база ~1.5–2 GiB → ~13+ GiB;
  на 16 GiB с ОС риск OOM/`exit(1)`. Не запускалось.
- Torch-эталон для S=512/1024/2048 и для `compiled=True` (S=256 проверен).
- Chunked prefill / перенос KV из `PrefillEngineC` в `FastEngineC` — в runtime отсутствует:
  `PrefillEngineC` не пишет KV-кэш, `Runtime.generate` для длинного промпта идёт S−1 шагами
  decode (O(S²) суммарно, см. 19.7 с / 30.4 с выше). `Runtime.prefill` даёт hidden/logits, но
  не продолжает генерацию.
- Конкурентный вызов prefill и batch на одной `prefill`-модели (общие `yout`).
- `service/` (cap=224, отдельный движок) не трогались.

## Рекомендации для 16 ГБ CPU

- **Практичные S:** до 512 — комфортно (RSS ~3 ГБ, ~6 с prefill); 1024 — приемлемо
  (RSS ~4.5 ГБ, ~16 с); 2048 — работает, но ~6–7 ГБ и ~70 с (29 ток/с); S=4096 без
  переработки буферов `yout` (стриминг/чанки) не рекомендуется.
- **`Runtime(max_len=...)`:** задавать под ожидаемый максимум `prompt + max_new_tokens`
  (KV 0.1465 MiB/токен; например `max_len=1024` → ~150 MiB), чтобы не пересоздавать decode-движок
  при росте. Default 128 безопасен: движок сам растёт под `need_len` (с переаллокацией KV).
  `max_len` не ограничивает `prefill` — он растёт до S независимо.
- **Время:** prefill растёт линейно + O(S²) attention: 10.5 мс/ток при 128–256, 11.6 при 512,
  15.5 при 1024, 34.3 при 2048 (≈4.4× за 2× S на 1024→2048). Decode: ~78–81 мс/ток до 256
  (доминируют 30 слоёв LUT + lm_head), 104 при 512, 169 при 1024, 345 при 2048 (attention O(S)).
- **Длинный чат:** для промптов >256 токенов `generate` дорог из-за decode-цикла; основной
  недостающий функционал — chunked prefill с записью KV и handoff в `FastEngineC`. Пока для
  длинного контекста использовать `prefill()` (скоринг/скрытые), либо принять ~30 с на 256
  токенов в `generate`.
- **Память prefill** освобождать перезапуском процесса (или добавить shrink/reset у `LutGroup`),
  т.к. `yout` после большого S остаются выделенными.

## Воспроизведение

```powershell
$env:LUT_BITNET_MODEL_DIR='D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t'
python -m pytest tests/test_long_context.py -q
python -m pytest tests -q -k "kernel_exact_int or long"
```

Числа таблицы получены одноразовым скриптом: `Runtime(threads=6, max_len=2048)` →
`prefill(ids[:S])` (дважды для детерминизма) и 4× `FastEngineC(model_decode, max_len=S+8).step_fused(..., pos=S+i)`.
