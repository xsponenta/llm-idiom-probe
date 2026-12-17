# llm-idiom-probe

**Чи розуміють великі мовні моделі українські фразеологізми?**

Датасет мінімальних пар (824 ідіоми, 8 717 варіантів речень) і чотири експерименти на 13 відкритих моделях
(0.6B–32B, серед них українські MamayLM і Lapa): чи вибирає модель правильне значення ідіоми, чи відрізняє
переносне вживання від буквального і де в моделі цю різницю видно.

Результати з довірчими інтервалами: [experiments/RESULTS.md](experiments/RESULTS.md).

## Встановлення

Python 3.11.

```bash
git clone https://github.com/xsponenta/llm-idiom-probe && cd llm-idiom-probe
python -m venv .venv
.venv/bin/pip install -r experiments/requirements.txt   # експерименти й аналіз
```

Для збирання датасету додатково:

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download uk_core_news_md
.venv/bin/python -m spacy download en_core_web_sm
```

## Дані

| Що | Де |
|---|---|
| Датасет `substitutions_v1.parquet` | у git не входить (ліцензія SimIdioms: лише академічне використання). Покласти в `data/processed/` або зібрати за [DATASET.md](DATASET.md) |
| Джерела ідіом | [SimIdioms](https://huggingface.co/datasets/KSE-RESEARCH-Group/sim-idioms), uk.wiktionary, [PARSEME 2.0](https://gitlab.com/parseme/sharedtask-data) |
| Відповіді й метрики 13 моделей | `data/results/gpu/` (у git) |
| Приховані стани моделей (101 ГБ) | HF [`KOTAYE/llm-idiom-probe-activations`](https://huggingface.co/datasets/KOTAYE/llm-idiom-probe-activations) |

## Запуск

Таблиці й графіки з готових результатів (CPU, до хвилини, датасет не потрібен):

```bash
.venv/bin/python experiments/analyze.py   # E1–E4 -> data/results/gpu/summary/
.venv/bin/python experiments/stats.py     # довірчі інтервали, контролі, зсув -> summary/stats/
```

Прогін моделей (GPU від 48 ГБ, потрібен датасет), спершу швидкий тест:

```bash
python experiments/behavioral.py --models qwen3-0.6b --limit-items 20
python experiments/lm_probe.py   --models qwen3-0.6b --limit-items 20
bash experiments/run_all.sh       # усі моделі, E1–E4
bash experiments/run_ctrl.sh      # контрольні питання і зсув активацій
```

Подробиці GPU-прогону: [experiments/README_VAST.md](experiments/README_VAST.md).
Збирання датасету крок за кроком: [DATASET.md](DATASET.md).

## Структура

| Шлях | Що там |
|---|---|
| `data_first_touch.ipynb`, `idiom_dataset_builder.ipynb` | Завантаження сирих даних і перший перегляд |
| `build_dataset.py`, `idiom_sources.py`, `substitutions.py`, `kobza_mine.py` | Збирання датасету |
| `labeling.py`, `agent_label.py` | Розмітка: люди в терміналі та LLM-анотатори |
| `prompts/` | Промпти генерації варіантів |
| `evaluate.py` | E1 через API (OpenRouter) |
| `experiments/behavioral.py` | E1: вибір значення ідіоми (T1) і «чи те саме значення» (T2) |
| `experiments/lm_probe.py` | E2 сюрпризал, E3 косинус по шарах, E4 лінійні проби |
| `experiments/questions_ctrl.py` | Контрольні питання E1 |
| `experiments/directions.py`, `steer.py` | Зсув активацій «переносне − буквальне» |
| `experiments/analyze.py`, `stats.py`, `e4_increment.py` | Аналіз і статистика |
| `experiments/*.sh`, `run_parallel.py` | Запуск на GPU |

## Автори

Станіслав Вус, Едвард Студент, Ігор Іванишин, Руслан Довгай, Віктор Сиротюк
