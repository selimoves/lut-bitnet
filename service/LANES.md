# 4-полосный LUT для неполных decode-батчей (B≤4)

## Что изменено

- `service/bitnet_service.c`: `bitnet_svc_batch_decode_impl` (fp32 и bf16 через общий impl)
  выбирает `lanes = (B <= 4 && !force8) ? 4 : 8`. Для `lanes=4` используется уже имеющаяся
  в ядре 4-полосная раскладка `b4_chunk_rows` + `build_b4_3` (таблица `4×81×4`), упаковка
  `xv` — `[blk][k][lanes]` через `pack_xv_lanes`; attention/norm/RoPE/KV/lm_head не менялись.
  Для B=5..8 остаётся прежний 8-полосный путь `b8_chunk_rows`.
- Экспортированы A/B-точки входа `bitnet_svc_batch_decode8` и
  `bitnet_svc_batch_decode8_bf16` (принудительный 8-полосный путь для любого B).
- `service/service.py`: `SvcEngine.decode_batch(..., force8=False)`; в `selftest` добавлен
  тест `i_lane4_vs_b8_bit_exact` — B=1..4, разные длины/позиции, 4 шага, сравнение
  hidden/logits бит-в-бит и greedy-последовательностей (входит в `all_ok`, для fp32 и bf16).
- `service/test_lanes.py`: отдельная проверка бит-в-бит + парные чередующиеся замеры
  `4-lane` vs `force8` (`--threads 6,12 --reps 5 --json service/lanes_results.json`).
- Попутно: `service/compat.py` искал WikiText-2 valid parquet на один каталог выше
  (`../ai-research/...` вместо `../../ai-research/...`) и падал на fallback-стрим из 1849
  токенов — `prefix` падал с assertion, а `bench` использовал пустые суффиксы. Добавлен
  правильный кандидат `root/ai-research/data/wikitext2/raw/valid.parquet`;
  `service/raw/wiki_stream.npy` перегенерирован (252 725 токенов).

## Бит-в-бит

`python service/test_lanes.py --threads 6 --skip-bench` (fp32 и bf16): для B=1..4
logits/hidden бит-в-бит совпадают с forced-b8, greedy совпадает, 5 шагов.
`service.py selftest --threads 6` (fp32) и `--kv-dtype bf16`: `ALL_OK: True` (exit code 0),
включая `i_lane4_vs_b8_bit_exact`, `f_fast_b1_vs_mode1_greedy`, `g_prefix_cache_unit`,
`h_bf16_unit` и прежние проверки chunked/prefix/continuous. В CI с весами selftest не
запускается (модель не скачивается); он проверяется локально/Docker с весами.

## Скорость decode-шага: b8 (`force8`) vs 4-lane

Парные чередующиеся замеры, 5 реп., медиана, один шаг с `do_lm_head=True`, prompt 64
токена, позиция 64, Ryzen 5 5500U (6C/12T), Windows. Фоновая нагрузка хоста 59–70%
(`LoadSampler`, фиксируется в `service/lanes_results.json`). `speedup = t_b8 / t_4lane`.

| Потоки | B | b8, мс/шаг | 4-lane, мс/шаг | Ускорение | b8 → 4-lane, ток/с |
|---|---|---|---|---|---|
| 6 | 1 | 199.1 | 188.7 | 1.06× | 5.02 → 5.30 |
| 6 | 2 | 199.3 | 190.5 | 1.05× | 10.04 → 10.50 |
| 6 | 3 | 193.6 | 194.6 | 0.99× | 15.49 → 15.41 |
| 6 | 4 | 218.8 | 197.7 | 1.11× | 18.28 → 20.23 |
| 6 | 8 | 209.5 | — | — | 38.20 (default=force8, отн. 1.03) |
| 12 | 1 | 200.5 | 195.7 | 1.02× | 4.99 → 5.11 |
| 12 | 2 | 201.6 | 192.3 | 1.05× | 9.92 → 10.40 |
| 12 | 3 | 203.2 | 191.1 | 1.06× | 14.76 → 15.70 |
| 12 | 4 | 205.4 | 205.0 | 1.00× | 19.47 → 19.51 |
| 12 | 8 | 210.3 | — | — | 38.04 (default=force8, отн. 0.98) |

Предыдущий прогон (нагрузка 59/67%) дал для B=1..4: t6 1.08/1.08/1.07/1.11×,
t12 1.04/1.07/1.03/1.12×. Вывод честный: на этом хосте выигрыш **≈1.03–1.12× на весь
decode-шаг** (B=4 ≈1.0–1.12×), а не 1.5–2×. Причины: (1) фиксированная не-LUT часть шага
— lm_head ~55–60 мс (~30%), нормы/attention/RoPE и OpenMP-барьеры (2 барьера × 4 LUT ×
30 слоёв на шаг); (2) на Zen2 4-lane уменьшает ширину векторных операций, но число
инструкций/обращений к таблицам на строку то же; (3) тот же A/B в ядре
(`bitnet_batch_decode_step_pool` vs `pool8`, 6 потоков, B=4) дал 1.03× (с lm_head) и
1.10× (без lm_head) — сервис ведёт себя так же, как ядро. B=8 идёт тем же 8-полосным
путём; отношение default/force8 0.98–1.03 — шум. Prefill не менялся (selftest/prefix
проходят бит-в-бит).

## Continuous vs static после 4-lane (`python service/service.py bench`)

Полный `bench` (R=8/16, batch_cap=8, chunk=64, 1 прогон на конфиг; фоновая нагрузка
50–77%, см. `service/results.json`), сгенерированные токены/с (makespan):

| Конфиг | t6 cont | t6 static | Δ | t12 cont | t12 static | Δ |
|---|---|---|---|---|---|---|
| R8 cached | 13.45 | 15.72 | −14% | 16.81 | 20.52 | −18% |
| R16 cached | 15.84 | 16.17 | −2% | 16.28 | 16.43 | −1% |
| R16 nocache | 12.20 | 13.42 | −9% | 14.60 | 17.32 | −16% |

Вывод «continuous хуже static по throughput» в основном сохранился: R16 cached — паритет
в пределах шума (в т.ч. TTFT лучше: 8788/8320 vs 9350/9037 мс), R8 cached и R16 nocache
всё ещё проигрывают 9–18%. Причина не в LUT, а в планировщике: continuous делает больше
decode-итераций с неполным батчем — R8 cached 42 шага (Bmean 4.33, 182 токена) против
31 (Bmean 5.87) у static; R16 nocache 69 (Bmean 5.30) против 61 (Bmean 6.00); плюс
prefill режется на чанки 64 (24–34 вызова prefill против 16–8) и его время не уменьшается
(R8 t6 prefill 6.66 vs 6.52 с). 4-lane удешевляет шаги B≤4 лишь на ~5–10%, чего не хватает
на компенсацию +25–35% шагов. Что осталось для планировщика (не делалось): не дробить
prefill/не запускать decode-итерации, пока батч не набрал целевой размер либо не истёк
таймаут; убирать prefill-чанки для коротких суффиксов; не тратить отдельные итерации на
частичные батчи при наличии готовых к prefill запросов.

## Проверки

```powershell
$env:LUT_BITNET_MODEL_DIR = 'D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t'
python service/service.py build
python service/service.py selftest --threads 6                  # ALL_OK: True
python service/service.py selftest --threads 6 --kv-dtype bf16  # ALL_OK: True
python service/service.py prefix                                # exact=True, greedy_eq=True (P=16/32/48, t6/12)
python service/test_lanes.py --threads 6,12 --reps 5 --json service/lanes_results.json
python service/service.py bench                                 # service/results.json
```

## Ограничения

- 4-lane включается только для `B<=4` в `bitnet_svc_batch_decode(_bf16)`; B=5..8 —
  прежний b8. `B1FastStream` использует отдельный fused decode-mode pool (k5/T8), не этот путь.
- Ускорение мало́ (~3–12% на шаг) из-за не-LUT части шага и OpenMP-барьеров; выигрыш
  выше на CPU, где 256-битные AVX2-операции дешевле/шире, и без lm_head/барьерного оверхеда.
- Числа сняты на загруженном хосте (50–77%); парные медианы по 5 реп. устойчивы по знаку,
  но абсолютные мс/токен плавают ±5%. `bench` — один прогон на конфиг; для строгих выводов
  используйте `bench12 --reps`.
- bf16 KV по-прежнему не бит-в-бит с fp32 (другой численный режим); 4-lane vs b8 бит-в-бит
  и в fp32, и в bf16.
