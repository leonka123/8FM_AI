# Обучение моделей `lu_sol`, `lu_astra` и `lu_cosmos` на Kaggle

Здесь лежит всё, чтобы обучить максимальные Classic-политики проекта
(`lu_sol`, `lu_astra` и её преемника `lu_cosmos`) на внешних мощностях, а не
на ноутбуке.

```
kaggle/
├── lu_sol-training.ipynb    # готовый ноутбук: клонирует репо и запускает обучение lu_sol
├── train_lu_sol.py          # возобновляемый драйвер обучения lu_sol
├── lu_astra-training.ipynb  # готовый ноутбук для lu_astra (12 ч, GPU)
├── train_lu_astra.py        # возобновляемый драйвер обучения lu_astra
├── lu_cosmos-training.ipynb # готовый ноутбук для lu_cosmos (признаки v5, учитель lu_astra)
├── train_lu_cosmos.py       # возобновляемый драйвер обучения lu_cosmos
└── README.md                # этот файл
```

> Для Google Colab используйте `colab/lu_astra-training-colab.ipynb`: тот же драйвер,
> но чекпоинты пишутся на Google Drive (`MyDrive/8FM_AI/lu_astra`) и прогон переживает
> отключение рантайма. См. раздел «Обучение на Google Colab» в корневом `README.md`.

> Для продолжения с чекпоинта (например, после Colab free-tier) используйте
> `kaggle/lu_astra-continue.ipynb` + `tools/package_kaggle_checkpoint.py`:
> локальные артефакты упаковываются в датасет `lu-astra-checkpoint`, ноутбук
> подхватывает его и продолжает с того же глобального шага.

> `lu_astra` — тот же движок и тот же формат JSON, что у `lu_sol`, но с **новым раскладом признаков v4** (250 / 42 вместо 158 / 32, включая историю прошлых рук), более широкой сетью (2048/1024/1024), счёт-ориентированной наградой и отбором чекпоинтов под цель 60+ очков. См. раздел «Модель `lu_astra`» ниже.

## Почему Kaggle и как используется GPU

У проекта два бэкенда обучения:

- **`numpy`** — эталонный: чистый Python + NumPy, тот же код, что играет в
  приложении. Узкое место — поштучный проигрыш игр, поэтому помогают только
  ядра CPU (`--workers 4`).
- **`torch`** — векторный: симулятор и сеть переписаны на PyTorch, тысячи игр
  играются одним батчем на GPU (или CPU), PPO считается автоградом. Веса
  экспортируются в тот же JSON, который грузит приложение, — на деплой это
  никак не влияет.

На CPU векторный бэкенд уже примерно **в 40 раз быстрее** эталонного
(≈3 мс/игру против ≈127 мс/игру для сети 512/256/256 и `v2`), а на GPU T4/P100
добавляется ещё больше. Поэтому на Kaggle включайте **Accelerator: GPU T4 x2**
и запускайте с `--backend torch --device cuda`. Если GPU недоступен, тот же
код идёт на CPU (`--backend numpy --workers 4` или `--backend torch --device cpu`).

Каждая сессия Kaggle — примерно 12 часов. Полный прогон не влезает в одну
сессию, поэтому драйвер учит **чанками** и продолжает в новой сессии с того
же шага.

## Быстрый путь (ноутбук)

1. Откройте [kaggle.com](https://www.kaggle.com) → **Create → New Notebook**.
2. **File → Import Notebook** → загрузите `lu_sol-training.ipynb`.
3. В панели **Settings** справа:
   - **Internet: On** (иначе `git clone` не пройдёт);
   - **Accelerator: GPU T4 x2** (подойдёт и P100).
4. **Save Version → Save & Run All (Commit)**.
5. Когда сессия закончится, загляните в **Output**: заберите
   `lu_sol.json` (лучшая модель) и `lu_sol-metrics.json`.
6. Чтобы продолжить — запустите ноутбук снова: он возобновит обучение.

## Ручной путь (терминал, любой Linux)

```bash
git clone https://github.com/leonka123/8FM_AI
cd 8FM_AI

# один прогон: чанк за чанком, пока не кончится бюджет времени
python kaggle/train_lu_sol.py \
    --work-dir /kaggle/working \
    --backend torch \
    --device cuda \
    --total-updates 6000 \
    --chunk-updates 200 \
    --games-per-update 512 \
    --warm-start-games 6000 \
    --time-budget-seconds 30000
```

Без GPU используйте `--backend numpy --workers 4 --games-per-update 48`
(или `--backend torch --device cpu`).

Если сессия прервалась — просто запустите команду ещё раз. Драйвер сам
прочитает `driver_state.json` и продолжит с того же глобального шага.

### Полезные флаги

| Флаг | Значение | По умолчанию |
|---|---|---|
| `--work-dir` | где лежат чекпоинты и состояние | `/kaggle/working` |
| `--backend` | `auto`, `numpy` или `torch` (`auto` = torch, если установлен) | `auto` |
| `--device` | устройство torch: `auto`, `cpu`, `cuda`, `cuda:0`, `mps` | `auto` |
| `--total-updates` | сколько всего апдейтов обучать | `6000` |
| `--chunk-updates` | размер одного чанка между сохранениями | `200` |
| `--games-per-update` | игр на апдейт | `48` numpy / `512` torch |
| `--workers` | параллельных процессов сбора игр (только numpy) | `4` |
| `--warm-start-games` | игр для behaviour cloning при старте с нуля | `6000` |
| `--time-budget-seconds` | остановиться до лимита сессии (`0` = без лимита) | `30000` |
| `--min-chunk-seconds` | не начинать чанк, если осталось меньше | `600` |
| `--reset` | забыть прошлое состояние и начать заново | выкл. |

## Что получается на выходе

В `--work-dir` появятся:

- `lu_sol.json` — **лучшая** модель по композитному скору
  (её и переносите в проект);
- `lu_sol-latest.json` — последняя сеть (нужна только для продолжения
  обучения);
- `lu_sol-metrics.json` — метрики по всем чанкам и сессиям
  (можно рисовать графики);
- `driver_state.json` — служебный файл с глобальным шагом и лучшим скором;
- `checkpoints/` — архив снимков каждые `--checkpoint-every` обновлений.

## Перенос модели на ноутбук

1. Скачайте `lu_sol.json` из **Output** (или скопируйте с `--work-dir`).
2. Положите в локальный проект, например в `models/lu_sol.json`.
3. Пользуйтесь как обычно:

```powershell
python -X utf8 -m eightfm eval-rl --model models/lu_sol.json --games 100 --seed-base 90000
python -X utf8 -m eightfm play-game --model models/lu_sol.json
```

> **Совместимость.** `lu_sol` использует расклад признаков `v2`
> (158 / 32), старая `lu_luna` — `v1` (115 / 25). Они не взаимозаменяемы как
> чекпоинты: продолжайте `lu_sol` только из `lu_sol`. При этом обе модели
> спокойно сосуществуют — сеть помнит свою версию признаков и грузится как есть,
> а в одной игре они могут играть друг против друга.

## Сколько это займёт

Замеры на локальной CPU-машине с сетью `lu_sol` (512/256/256) и раскладом `v2`:

| Операция | Время |
|---|---|
| Сбор игр, эталонный NumPy-бэкенд | ~127 мс/игру |
| Сбор игр, torch-бэкенд на CPU (батч 512) | ~3 мс/игру (**≈40×**) |
| PPO-апдейт (батч 1024, 8 эпох) | доли секунды |
| Полная оценка (60 игр × 4 противника × 5 форматов + 40 личных встреч) | ~2 мин (последовательно) |

На GPU T4/P100 векторный сбор и PPO идут ещё быстрее; точная цифра зависит
от карты, поэтому ориентируйтесь на счётчик `games` в логе драйвера.
Оценка по-прежнему считается на NumPy и стоит около 2 минут, но запускается
раз в 50 апдейтов (`--eval-every`). С батчем 512 игр один апдейт на GPU —
это секунды, так что 6000 апдейтов реально пройти за одну–две сессии с
учётом `--time-budget-seconds`. Хотите быстрее — уменьшите
`--total-updates`; хотите сильнее — увеличивайте.

## Восстановление после обрыва

Драйвер специально пишет `latest`-чекпоинт каждые несколько апдейтов. Даже
если процесс убьют жёстко, следующий запуск:
1. прочитает `driver_state.json` (или, если его нет, начнёт с шага 0);
2. загрузит `lu_sol-latest.json`;
3. продолжит с сохранённым learning rate и энтропией.

Расписание `learning rate`/`энтропии` вычисляется от **глобального** шага,
поэтому при возобновлении оно не «перезапускается», а плавно продолжается.

## Модель `lu_astra`

`lu_astra` — самая широкая развёртываемая политика проекта. Она использует
тот же проверенный движок и тот же JSON-формат `RLNetwork`, что и `lu_sol`,
поэтому чекпоинт сразу работает в приложении и турнире. Главное отличие —
**расклад признаков v4** (с историей прошлых рук) и подбор гиперпараметров под
цель «60+ очков».

> **Актуальный замер силы.** В общем турнире на 300 партий `lu_sol` идёт впереди
> `lu_astra` (win rate 0.340 против 0.293), и в зеркальном контроле на 1500
> партий тоже (0.279 против 0.237). Поэтому моделью по умолчанию в ассистенте
> выбрана `lu_sol`, хотя `lu_astra` остаётся сильной альтернативой.

| Параметр | `lu_sol` (v2) | `lu_astra` (v4) |
|---|---|---|
| **расклад признаков** | v2: 158 / 32 | **v4: 250 / 42** (включая историю рук) |
| сеть (hidden1/hidden2/action) | 512/256/256 | **2048/1024/1024** |
| всего обновлений | 6000 | **15000** |
| PPO-эпох на батч | 8 | **6** (меньше эпох, больше игр) |
| games per update | 512 | **1024** |
| batch size | 1024 | **4096** |
| warm start | 6000 игр / 16 эпох | **20000 игр / 20 эпох** |
| лига | 65% / пул 12 | **85% / пул 24** |
| живой оппонент `lu_sol` | — | **вес 0.35** (учится обыгрывать чемпиона напрямую) |
| терминальная награда | win 1.5 / score 0.4 / success 0.4 | **win 1.0 / score 1.2 / success 1.5** |
| метрика отбора | `_composite_score` (win-rates) | **`_goal_composite_score`: жёсткий гейт «обыграй `lu_sol`», затем mean_score + success** |
| отбор лучшего | против `classic-rl` | **против `lu_sol`** (100 игр на размер стола) |
| learning rate | 3e-4 → 2e-5 | **3e-4 → 5e-6** |
| entropy | 0.035 → 0.003 | **0.03 → 0.001** |

### Быстрый путь (ноутбук)

1. Kaggle → **Create → New Notebook** → **File → Import Notebook** →
   `kaggle/lu_astra-training.ipynb`.
2. **Settings**: **Internet: On**, **Accelerator: GPU T4 x2** (или P100).
3. **Save Version → Save & Run All (Commit)**.
4. Заберите из **Output** `lu_astra.json`, `lu_astra-latest.json`,
   `lu_astra-metrics.json` и `tournament_astra_report.json`.

> **Продолжение между сессиями.** `/kaggle/working` не сохраняется в новой версии
> ноутбука. Скачайте Output прошлого прогона, загрузите его как Kaggle Dataset
> (например, `lu-astra-checkpoint`) и подключите к новой версии. Ячейка `resume`
> скопирует `lu_astra-latest.json` и `driver_state.json` в `/kaggle/working`, и
> драйвер продолжит с того же глобального шага с монотонным LR/энтропией.

### Ручной путь

```bash
git clone https://github.com/leonka123/8FM_AI
cd 8FM_AI
python kaggle/train_lu_astra.py \
    --work-dir /kaggle/working \
    --total-updates 15000 \
    --chunk-updates 200 \
    --time-budget-seconds 39600
```

Драйвер сам подхватит `lu_astra-latest.json` и `driver_state.json` при
повторном запуске. `--time-budget-seconds 39600` (11 ч) оставляет запас, чтобы
сессия успела сохранить чекпоинты до лимита Kaggle (~12 ч).

Полезные флаги: `--hidden1/--hidden2/--action-hidden` (ширина сети),
`--ppo-epochs`, `--league-fraction`, `--snapshot-pool-size`,
`--champion-league-weight` (доля мест в лиге против `lu_sol`, по умолчанию 0.35,
`0` — отключить),
`--selection-opponent` (по умолчанию `models/lu_sol.json`, `none` — отключить),
`--head-to-head-games`, `--eval-every`, `--eval-games`, `--device`, `--seed`,
`--reset`, `--win-weight`, `--placement-weight`, `--score-weight`,
`--success-weight`, `--margin-weight`, `--goal-selection/--no-goal-selection`.

Локальный smoke-тест (несколько секунд на CPU):

```bash
python -X utf8 -m eightfm train-lu-astra --updates 2 --games-per-update 8 \
    --players 3 --device cpu --hidden1 64 --hidden2 32 --action-hidden 32 \
    --warm-start-games 4 --bc-epochs 1 --eval-every 0 --selection-opponent none \
    --checkpoint-every 0 --plot none
```

### Турнир после обучения

```bash
python -X utf8 -m eightfm tournament \
    --participants luna,sol,astra,supervised,greedy,rl_classic \
    --astra models/lu_astra.json \
    --players 3,4,5,6,7 --games 100 \
    --output tournament_astra_report.json
```

## Модель `lu_cosmos`

`lu_cosmos` — преемник `lu_astra` с **признаками v5 (348 / 49)**: та же сеть
`2048/1024/1024` и тот же JSON-формат `RLNetwork`, но модель учится
**моделировать соперников** — кто что, скорее всего, держит, кто близок к комбо
и какая наша карта сильнее всего им мешает. Учитель behaviour cloning и живой
чемпион для гейта отбора — `lu_astra`.

| Параметр | `lu_astra` (v4) | `lu_cosmos` (v5) |
|---|---|---|
| **расклад признаков** | v4: 250 / 42 | **v5: 348 / 49** (модель соперников) |
| сеть (hidden1/hidden2/action) | 2048/1024/1024 | 2048/1024/1024 (та же) |
| учитель BC | комбо-политика | **`lu_astra`** |
| warm start | 20000 игр / 20 эпох | **8000 игр / 6 эпох** |
| живой чемпион в лиге | `lu_sol`, вес 0.35 | **`lu_astra`, вес 0.4** |
| гейт отбора | обыграть `lu_sol` | **обыграть `lu_astra`** |
| learning rate | 3e-4 → 5e-6 | 2e-4 → 4e-6 |
| entropy | 0.03 → 0.001 | 0.02 → 0.0008 |
| seed | 82026 | 82027 |

Warm start укорочен осознанно: при 20 эпохах BC от сильного учителя сеть почти
дословно запоминает его политику (точность 0.995, энтропия 0.008), и PPO
перестаёт исследовать. 6 эпох дают хороший старт, но оставляют место для RL.

### Быстрый путь (ноутбук)

1. Kaggle → **Create → New Notebook** → **File → Import Notebook** →
   `kaggle/lu_cosmos-training.ipynb`.
2. **Settings**: **Internet: On**, **Accelerator: GPU T4 x2** (или P100).
3. **Save Version → Save & Run All (Commit)**.
4. Заберите из **Output** `lu_cosmos.json`, `lu_cosmos-latest.json`,
   `lu_cosmos-metrics.json` и `tournament_cosmos_report.json`.

Ноутбук сам находит учителя `lu_astra` — в репозитории (`models/lu_astra.json`)
или в подключённом датасете (`lu-astra-checkpoint`).

> **Продолжение между сессиями.** Как и у `lu_astra`: скачайте Output прошлого
> прогона, загрузите его как Kaggle Dataset (например, `lu-cosmos-checkpoint`)
> и подключите. Ячейка `resume` скопирует `lu_cosmos-latest.json` и
> `driver_state.json` в `/kaggle/working`. Драйвер проверит, что версия признаков
> совпадает (иначе откажется продолжать, пока не передать `--reset`).

### Ручной путь

```bash
git clone https://github.com/leonka123/8FM_AI
cd 8FM_AI
python kaggle/train_lu_cosmos.py \
    --work-dir /kaggle/working \
    --total-updates 12000 \
    --chunk-updates 100 \
    --time-budget-seconds 39600 \
    --bc-teacher models/lu_astra.json \
    --selection-opponent models/lu_astra.json
```

Локальный smoke-тест (несколько секунд на CPU):

```bash
python -X utf8 -m eightfm train-lu-cosmos --updates 2 --games-per-update 8 \
    --players 3,4 --device cpu --hidden1 64 --hidden2 32 --action-hidden 32 \
    --warm-start-games 4 --bc-epochs 1 --eval-every 0 --checkpoint-every 0 \
    --bc-teacher models/lu_astra.json --selection-opponent models/lu_astra.json \
    --plot none
```

### Турнир после обучения

```bash
python -X utf8 -m eightfm tournament \
    --participants luna,sol,astra,cosmos,supervised,greedy,rl_classic \
    --astra models/lu_astra.json \
    --cosmos models/lu_cosmos.json \
    --players 3,4,5,6,7 --games 100 \
    --output tournament_cosmos_report.json
```
