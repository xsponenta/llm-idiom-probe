# Експерименти E1–E4 на Vast.ai

| Скрипт | Що робить | Вихід (`data/results/gpu/<model>/`) |
|---|---|---|
| `behavioral.py` | **E1**: T1/T2 без генерації. T1 — ймовірність літер A–F на наступному токені; T2 — ймовірність усього слова «так» / «ні» (teacher forcing). Питання будуються так само, як у `evaluate.py` (seed 42), тож результати порівнянні з OpenRouter | `e1.jsonl` |
| `lm_probe.py` | Один прохід по реченнях без chat-шаблону. **E2** — сюрпризал спану, 3 токенів після нього і всього речення. **E3** — косинус до ORIG (і до NEUTRAL у нейтральній рамці) по шарах, три пулінги: середнє по спану, по токенах після спану і по всьому реченню. **E4** — ознаки (середнє по спану, усі шари) для ORIG / NEUTRAL / LIT_CONTEXT. `SAVE_ACTS=1` зберігає ще й усі активації (див. `RESULTS.md`) | `lm_probe/shard_*.parquet`, `*.npz` |
| `analyze.py` | Таблиці й графіки E1–E4. E4: логістична регресія по шарах, GroupKFold за ідіомою (у тесті лише нові ідіоми) + контроль з перемішаними мітками | `data/results/gpu/summary/` |
| `run_all.sh` | Усі моделі підряд, потім `analyze.py`. Перезапуск безпечний: готове пропускається | `data/results/gpu/logs/` |
| `run_ctrl.sh` | Уся GPU-сесія плану до фіналу. Контрольні питання E1-T1 (`questions_ctrl.py`: NEUTRAL_RAND, усі циклічні зсуви варіантів, варіанти без речення) на 7 моделях, дві черги на 2 GPU, потім `run_steer.sh` і `stats.py`. Див. розділ 4а | `e1_ctrl.jsonl` |
| `run_steer.sh` | Зсув активацій (`steer.py`) на Gemma3-4B і Qwen3-4B, по одній на GPU: dev (шари × α), потім test (обрані шар і α, крива α, випадковий напрямок) | `steer_dev.jsonl`, `steer_test.jsonl` |

Робоча вибірка — без `flag_grammar` (8 593 варіанти).

## 1. Інстанс

- **GPU: від 48 ГБ** (A6000 48 GB, L40S, A100 40/80 GB). Моделі на 12–14B у bf16 займають 24–28 ГБ, на 24 ГБ (RTX 4090) вони не влізуть. Якщо є тільки 4090, ганяйте `MODELS="qwen3-0.6b qwen3-1.7b qwen3-4b qwen3-8b gemma3-4b mamaylm-4b llama3.1-8b"`.
- **Диск: від 100 ГБ.** Кожну модель після прогону видаляємо з кешу (`CLEANUP=1`), тож одночасно на диску лежить лише одна.
- Образ: будь-який PyTorch (CUDA 12.x).

## 2. Підготовка

```bash
git clone https://github.com/xsponenta/llm-idiom-probe && cd llm-idiom-probe
pip install -r experiments/requirements.txt
mkdir -p data/processed
# з локальної машини (датасет не в git): scp -P <port> data/processed/substitutions_v1.parquet root@<ip>:~/llm-idiom-probe/data/processed/
export HF_TOKEN=hf_...        # потрібен для gemma*, llama*: спершу прийміть ліцензію на сторінці моделі на HF
```

## 3. Спершу швидкий тест (5 хв)

```bash
python experiments/behavioral.py --models qwen3-0.6b --limit-items 20
python experiments/lm_probe.py   --models qwen3-0.6b --limit-items 20
python experiments/analyze.py --tag _limit20
```

Тест пише в ті самі папки, тому перед нічним запуском видаліть його результати: `rm -rf data/results/gpu`.
Заодно подивіться в лозі, скільки секунд пішло на 20 ідіом. Повний прогін займе приблизно в 40 разів більше на кожну модель.

## 4. Нічний запуск

```bash
nohup bash experiments/run_all.sh > run.log 2>&1 &
tail -f run.log                                  # прогрес; деталі в data/results/gpu/logs/<model>.log
```

Інший список моделей: `MODELS="qwen3-1.7b gemma3-12b mamaylm-12b" nohup bash experiments/run_all.sh > run.log 2>&1 &`.
Скорочені назви моделей і їхні HF id є в `experiments/common.py` (`MODELS`); можна передати й повний HF id.

Якщо машина перезавантажилась або процес упав, запустіть ту саму команду ще раз: готові питання й шарди пропускаються.

## 4а. Контрольні питання E1 (план до фіналу)

```bash
nohup bash experiments/run_ctrl.sh > ctrl.log 2>&1 &   # Qwen3 4B/14B/32B, Gemma3 4B/12B, MamayLM 4B/12B
```

41 076 питань T1 на модель, приблизно в 4.8 раза більше, ніж питань T1 у першому прогоні. Зсув 0 збігається з першим
прогоном (`e1.jsonl`), тож це заодно перевірка відтворюваності. `stats.py` порівнює з `e1.jsonl`, тому
`data/results/gpu/<model>/e1.jsonl` має лежати поруч (або запускайте `stats.py` локально після копіювання).

Зсув активацій потребує `data/results/gpu/<model>/steer/directions.npz` (його немає в git). Найпростіше скопіювати
файл з машини, де запускали `directions.py`:
`scp -P <port> -r data/results/gpu/{gemma3-4b,qwen3-4b}/steer root@<ip>:~/llm-idiom-probe/data/results/gpu/...`.
Без нього `run_steer.sh` сам перерахує напрямки з активацій HF (≈5 ГБ на модель). `split.json` і `steer_config.json`
лежать у git, у `summary/steer/`.

## 4б. Те саме, але якнайшвидше: `run_parallel.py`

`run_ctrl.sh` розрахований на 2 GPU, і половину часу там займає Qwen3-32B. `run_parallel.py` робить ту саму роботу
(контрольні питання на 7 моделях, зсув на 2, `stats.py`) на будь-якій кількості GPU:
- питання кожної моделі ріже на шматки за реченнями;
- кожен шматок віддає окремому процесу на вільному GPU;
- 32B на картах 48 ГБ отримує 2 GPU, на 80 ГБ — один;
- моделі завантажуються паралельно з роботою, і GPU стартують, щойно готові перші моделі 4B;
- наприкінці зливає шматки у звичні `e1_ctrl.jsonl` / `steer_*.jsonl`.

**Інстанс:** 4–8 GPU, краще 80 ГБ (H100 / A100 80GB), диск від 250 ГБ (усі 7 моделей лишаються в кеші, ~170 ГБ).

```bash
python experiments/run_parallel.py --dry-run --tflops 200     # план і груба оцінка часу (H100 ~200, A100 ~100, L40S ~90)
# швидкий тест планувальника (~5 хв), в окрему папку:
S=/workspace/smoke; mkdir -p $S/summary $S/qwen3-4b
cp -r data/results/gpu/summary/steer $S/summary/ && cp -r data/results/gpu/qwen3-4b/steer $S/qwen3-4b/
IDIOM_RESULTS=$S python experiments/run_parallel.py --models qwen3-4b --steer-models qwen3-4b --limit-items 3
# повний прогін
nohup python experiments/run_parallel.py > par.log 2>&1 &
tail -f par.log                                               # старт/кінець кожної задачі + статус щохвилини
```

Оцінка без урахування завантаження моделей (`--dry-run`; ефективна швидкість GPU — припущення, перевіряйте за
`par.log`): 2×RTX PRO 6000 ≈ 1–2 год, 2×H100 ≈ 0.7–1.5 год, 2×48 ГБ ≈ 2–4 год, 8×H100 ≈ 0.2–0.4 год.
Кожне питання E1-T1 рахується за один прохід (промпт + `**`): після промпту розподіл той самий, що й при окремому
проході, а обчислень удвічі менше. Перевірено на Qwen3-0.6B: різниця лог-ймовірностей ≤ 1.4e-4.
Перезапуск — та сама команда: шматки продовжуються зі своїх файлів. Задача, що впала двічі, позначається `!!!`
у `par.log`, логи задач лежать у `data/results/gpu/logs/par_*.log`.

## 5. Забрати результати

```bash
# на локальній машині
scp -P <port> -r root@<ip>:~/llm-idiom-probe/data/results/gpu ./data/results/
```

Файли `*.npz` (ознаки для E4) важать сотні МБ на модель. Якщо вони не потрібні локально, достатньо забрати `summary/`, `*.parquet` і `e1.jsonl`.

## Що в підсумку

- `e1_T1_accuracy.*`, `e1_T2_accuracy.*`: точність за умовами.
- `e1_format_mass`: яку частку ймовірності модель віддає на допустимі відповіді (якщо мала, модель «не тримає формат»).
- `e1_partial_reading`: як модель читає PARTIAL.
- `e1_T1_orig_by_source`: природні речення проти згенерованих рідкісних ідіом.
- `e2_surprisal`: сюрпризал за умовами. Окремо в `summary.txt` різниця PARTIAL − ORIG по кожній ідіомі.
- `e3_similarity.png`, `e3_<model>.csv`: косинус до ORIG по шарах. У `summary.txt` — шар, з якого SYN_LIT ближчий до оригіналу, ніж PARTIAL.
- `e4_probe.*`: ROC-AUC проби «переносне / пряме» на нових ідіомах по шарах і контроль із перемішаними мітками.
