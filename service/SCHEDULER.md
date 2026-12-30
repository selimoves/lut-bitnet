# Планировщик continuous batching: политики, chunked prefill, prefix cache

## Что изменено

- `service/service.py`, `run_schedule_svc(..., policy=None, admit_order="fifo")`: добавлены
  политики `static`, `continuous`, `refill`, `decode-priority` (дефолт при `policy=None` —
  прежний `mode`, поведение и API не сломаны):
  - `static` — как раньше: батч до `batch_cap`, prefill полного промпта без decode,
    слоты освобождаются только при полном опустошении батча;
  - `continuous` — как раньше: допуск на любой свободный слот, один prefill-чанк + decode
    в одной итерации (смешанные шаги);
  - `refill` — допуск на любой свободный слот (refill при освобождении каждого слота), но
    prefill выполняется только в отдельных шагах без decode (нет mixed-шагов); это
    «hybrid» static + немедленный refill;
  - `decode-priority` — допуск на свободный слот, decode активных приоритетнее prefill:
    prefill запускается только когда декодирующих запросов нет (на практике это
    «замораживает» prefill и убивает батчинг — см. таблицу).
  - `chunk_size <= 0` = полный промпт без дробления (для `static` всегда полный, как раньше);
  - `admit_order="longest"` — очередь допуска сортируется по `max_new_tokens` по убыванию
    (LPT-эвристика против длинного хвоста); `"fifo"` — прежний порядок.
- CLI: `python service/service.py bench_sched ...` — матрица политик/чанков/кэшей/потоков с
  парным чередованием, `LoadSampler` и записью в `service/scheduler_results.json`
  (`--policy`, `--chunk-size`, `--admit-order`, `--caches`, `--prefix`, `--R`, `--batch-cap`,
  `--verify`). `bench --policy P` запускает ту же матрицу с добавленным baseline `static`;
  старый `bench` без `--policy` не изменён.
- `selftest`: добавлена проверка `e2_refill_full_chunk_cache_vs_single` (refill, полный
  промпт, кэш) — greedy бит-в-бит с одиночным B=1, входит в `all_ok`. `all_ok` также
  включает `f_fast_b1_vs_mode1_greedy`, `g_prefix_cache_unit` и `h_bf16_unit`;
  `selftest` возвращает exit code 0 при `ALL_OK: True` и 1 иначе.
- `PrefixKVCache` и `SvcEngine` не меняли арифметику; бит-точность сохранена (позже добавлены только валидации и `template_payloads`).

## Варианты и почему они проигрывают/выигрывают

Стоимость decode-шага в b8-LUT почти не зависит от B (~0.18–0.20 с/шаг на этом хосте при
B=1 и B=8, см. `LANES.md`), поэтому makespan определяется числом decode-вызовов (и числом
prefill-вызовов, если резать промпт на чанки), а не средним размером батча.

1. **Chunked prefill.** На R=8, cached P32, B=8, t12 (suffix после кэша 32..128 токенов):

   | chunk | prefill calls | decode steps | mixed iters | prefill tok/s | makespan, с / Load |
   |---|---|---|---|---|---|
   | static (full) | 8 | 31 | 0 | 80.3 | 20.32 / 96% |
   | continuous 64 | 12 | 42 | 11 | 76.1 | 20.40 / 95% |
   | continuous 128 | 8 | 38 | 7 | 71.9 | 19.63 / 96% |
   | continuous 256 | 8 | 38 | 7 | 74.2 | 17.19 / 90% |
   | continuous full (0) | 8 | 38 | 7 | 86.5 | 15.84 / 84% |

   Хост во время этой серии был загружен и нагрузка падала по ходу (96%→84%), поэтому
   абсолютные времена этой таблицы непарные; детерминированно видны шаги/вызовы: чанк 64
   добавляет +4 decode-шага (42 vs 38) и +4 prefill-вызова (12 vs 8) на R8, и ~10–15%
   падения prefill tok/s. Для cached P=32/48 максимальный suffix = 128 токенов, поэтому
   чанк ≥128 уже не дробит промпт; для nocache (промпты до 160) полный промпт — только
   чанк ≥256 или 0. Даже без дробления `continuous` теряет 7 шагов на R8 (38 vs 31):
   prefill каждого следующего запроса перемежается с decode уже готовых, из-за чего
   старты/финиши «размазываются» и объединение decode-интервалов растёт.

2. **Политики допуска** (R=16, cached P32, B=8, t12, 1–2 прогона на вариант):

   | Политика | admit order | decode steps | mixed | makespan, с | ток/с | TTFT p50/p90, мс |
   |---|---|---|---|---|---|---|
   | static | fifo | 61 | 0 | 30.58* | 12.50* | 11888 / 22222* |
   | continuous 64 | fifo | 63 | 23 | 23.47** | 16.28** | 8320 / 17583** |
   | continuous 64, longest | longest | 63 | 33 | 35.97 | 10.62 | 15739 / 30052 |
   | continuous full, longest | longest | 53 | 15 | 32.38 | 11.80 | 14733 / 26836 |
   | refill full | fifo | 57 | 0 | 28.60* | 13.36* | 10088 / 20860* |
   | **refill full** | **longest** | **46** | **0** | **25.42*** | **15.03*** | **9766 / 19921*** |
   | decode-priority full (R8) | fifo | 182 | 0 | 36.77 | 5.17 | 14701 / 28874 |

   `*` медианы нескольких прогонов (Load 82–94%); `**` исторический прогон из `results.json`
   (Load 50–77%). `decode-priority` на R8: пока декодируется один запрос, prefill остальных
   не идёт, батч разваливается на B=1 (182 шага вместо 31).
   `refill` без `longest` (fifo) уже даёт −4 шага (61→57) и лучше TTFT: заменяет
   освободившийся слот сразу, не дожидаясь опустошения волны. `longest` (LPT) дополнительно
   убирает длинный хвост (57→46 шагов, −19% decode-вызовов): сначала запускаются запросы с
   наибольшим `max_new_tokens`, короткие добирают освободившиеся слоты.

## Основные замеры: static vs refill (full, longest)

Парные/чередующиеся прогоны, `batch_cap` как в строке, метрики — медиана/типичный прогон;
`Load` — фоновая нагрузка хоста (`LoadSampler`, в `scheduler_results.json` у каждого запуска).

| Конфиг | Load | static: makespan / ток/с / TTFT p50/p90 / steps | refill+longest: makespan / ток/с / TTFT p50/p90 / steps | Δ throughput |
|---|---|---|---|---|
| R16 B8 cached P32 t12 (медиана) | 82–94% | 30.58 с / 12.50 / 11888/22222 / 61 | 25.42 с / 15.03 / 9766/19921 / 46 | **+20%** |
| R16 B8 cached P32 t6 (медиана 2×2) | 57–62% | 28.95 с / 13.20 / 11778/21703 / 61 | 25.83 с / 14.79 / 10775/21523 / 46 | **+12%** |
| R16 B8 cached P48 t12 | 76% | 24.75 с / 15.43 / 9381/17784 / 61 | 22.14 с / 17.25 / 8890/17877 / 46 | **+12%** |
| R16 B8 cached P48 t6 | 53–62% | 28.91 с / 13.21 / 11502/21500 / 61 | 26.63 с / 14.35 / 11336/22300 / 46 | **+9%** |
| R16 B8 nocache P32 t12 (2 прогона) | 79–86% | 28.99 с / 13.18 / 12267/22061 / 61 | 27.10 с / 14.22 / 11182/22399 / 46 | **+7%** (0…+16%) |
| R16 B8 nocache P32 t6 | 60–63% | 35.64 с / 10.72 / 15193/27754 / 61 | 31.66 с / 12.07 / 13815/26687 / 46 | **+13%** |
| R16 B4 cached P32 t12 (2 прогона) | 72–79% | 34.48 с / 11.11 / 14752/28223 / 116 | 30.43 с / 12.65 / 14108/26338 / 92 | **+13%** (пары +9…+15%) |
| R16 B4 cached P32 t6 | 63% | 39.51 с / 9.67 / 17171/32670 / 116 | 35.09 с / 10.89 / 16977/30811 / 92 | **+13%** |
| R8 B4 cached P32 t12 | 72–75% | 17.35 с / 10.95 / 5543/11177 / 58 | 15.22 с / 12.48 / 5634/11658 / 46 | **+14%** |
| R8 B8 cached P32 t12 (2×2) | 74–79% | 11.48–11.86 с / 16.0–16.5 / 2711/5700 / 31 | 11.54–12.30 с / 15.4–16.5 / 3457/5783 / 31 | ~0 (паритет) |
| R8 B8 cached P48 t12 | 75–77% | 12.13 с / 15.66 / 2816/5823 / 31 | 12.16 с / 15.63 / 3472/5801 / 31 | ~0 (паритет) |
| R8 B8 cached P32 t6 | 49–52% | 13.93 с / 13.64 / 3623/7423 / 31 | 13.58 с / 13.99 / 4068/7056 / 31 | ~+2% (шум) |

Память не изменилась: KV-пул fp32 275.3 МБ (bf16 137.6 МБ), prefix-кэш на 64 блока
(157 МБ fp32 / 79 МБ bf16, фактически занято ~4.9 МБ под P32 = 2 блока); политики только
меняют порядок/момент допуска, новых буферов нет (`kv_pool_bytes`, `rss_*`, `prefix_cache`
пишутся в каждый summary в `service/scheduler_results.json`).

## Вывод и рекомендация

- **Continuous можно сделать лучше static, но не «классическим» continuous с интерливингом.**
  Выигрыш даёт `refill` (prefill только в decode-свободных шагах + немедленный refill слота)
  без дробления промпта (`chunk_size=0`) и с `admit_order="longest"`:
  - при `R > B` (R16 B8/B4, R8 B4): −6…−21% decode-шагов (61→46, 116→92, 58→46),
    throughput +7…+20%, TTFT p50/p90 как правило лучше или на уровне static; особенно
    заметно при `B=4` и `R16`, где static тратит больше волн/хвостов;
  - при `R <= B` (R8 B8): шагов столько же (31), throughput паритет; `longest` при этом
    ухудшает TTFT p50 (короткие запросы ждут prefill более длинных) — здесь лучше
    `static`/`fifo`.
- **Рекомендация:** для BitNet-сервиса по умолчанию оставлять `static` (особенно при
  R ≤ B и для предсказуемого TTFT); при очередях R > B включать
  `policy="refill", chunk_size=0, admit_order="longest"` (или хотя бы `refill/full`) —
  это единственный вариант, который стабильно бьёт static и по throughput, и по TTFT.
  Обычный `continuous` с chunk 64 — не рекомендуется (больше шагов и prefill-вызовов);
  `decode-priority` — не рекомендуется (разваливает батч до B=1).
- Chunked prefill 64 в continuous даёт +4 decode-шага и +4 prefill-вызова на R8 и ~10–15%
  потери prefill tok/s; чанк ≥128 для cached P32/48 (или ≥256/full для nocache) эквивалентен
  полному промпту.

## Проверки

```powershell
$env:LUT_BITNET_MODEL_DIR = 'D:\projects\_other_\ai-research\models\_cache\bitnet-2b4t'
python service/service.py selftest --threads 6                  # ALL_OK: True (fp32)
python service/service.py selftest --threads 6 --kv-dtype bf16  # ALL_OK: True (bf16)
python service/service.py prefix                                # exact=True, greedy_eq=True
python service/test_lanes.py --threads 6,12 --reps 2            # bit_exact all: True
python service/service.py bench_sched --threads 12 --reps 2 --R 16 --caches cached `
  --prefix 32 --policy static,refill --chunk-size 0 --admit-order longest --verify refill
```

Бит-точность выбранной политики: `refill` (full, cached, longest) vs одиночный B=1 —
`all_equal=True` для 8 запросов (G=8, `verify` в `scheduler_results.json`); то же для
`refill` fifo в `selftest` `e2_refill_full_chunk_cache_vs_single` (fp32 и bf16).
`selftest` fp32/bf16 — `ALL_OK: True`; `prefix` — `exact=True/greedy_eq=True` на P=16/32/48
t6/t12; `test_lanes.py` — бит-в-бит и бенч проходят.

## Ограничения

- Хост был загружен (Load 50–99% в разных сериях), поэтому абсолютные makespan/ток/с
  плавают; детерминированные метрики (decode steps, prefill calls, mixed iters) устойчивы,
  а парные прогоны дают согласованный знак выигрыша (R16/B4). Для строгих чисел нужен
  незагруженный хост и больше повторов.
- `admit_order="longest"` использует известный `max_new_tokens`, но не реальную длину
  (EOS/ранняя остановка неизвестны); на реальном трафике с EOS и стриминговыми приходами
  выигрыш LPT может быть меньше, а приоритизация длинных ухудшает TTFT коротких запросов
  (видно на R8 B8).
- Все замеры — fp32 KV (selftest/verify также bf16); bf16-бенч политик не снимался.
- Память/prefix cache не оптимизировались; замеры на одном хосте (Ryzen 5 5500U) и одной
  модели BitNet-2B4T.
