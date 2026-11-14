# One Piece — классификация персонажей (SPbU Deep Learning / Kaggle)

**Итог соревнования: 3-е место.** Работа посвящена классификации персонажей аниме One Piece по изображениям: **18 классов**, 2 915 уникальных обучающих изображений, 849 тестовых изображений. Python, PyTorch, `timm`, Kaggle GPU.

> **Важно для преподавателя:** нужно различать качество автоматически обученной модели и результат отправки, дополненной ручной проверкой. Лучший **автоматический** Public F1 = **0.98584** (V2, ансамбль пяти ConvNeXt). Отправка V4 получила **Public F1 = 1.00000** после ручной правки **15 ответов** по тестовым изображениям. V4 **не является** новым обучением нейросети и не отражает автономное качество модели. Финальное место в соревновании — **3-е** (итоговый Private F1 в этой копии материалов не зафиксирован).

## Структура проекта

```text
onepiece_kaggle/
├── train.py, common.py                 # Обучение ConvNeXt, общий код
├── predict.py                          # Inference, TTA, ансамбль моделей
├── prepare_data.py                     # Распаковка / разделение на 5 фолдов
├── small_model.py, train_small.py      # Собственная компактная CNN (эксперимент)
├── check_validation.py, review_matches.py
├── notebooks/                          # 4 последовательные версии Kaggle
├── results/                            # Сохранённые submission и ручные исправления
├── data/                               # CSV-разметка и метаданные; без изображений в Git
├── raw/                                # Исходные архивы; не публикуются
├── checkpoints/                        # Скачанные .pt; не входят в ZIP
├── outputs/                            # Сгенерированные локально файлы
├── reproduce_manual_submission.py      # Точно воспроизводит CSV V4 из V2 + ручных меток
└── inspect_checkpoints.py              # Выводит метаданные скачанных весов
```

## История экспериментов

| Версия | Метод | Public F1 | Комментарий |
|---|---|---:|---|
| V1 | Одна предобученная ConvNeXt Tiny, fine-tuning | 0.97405 | Первая отправка |
| V2 | Ансамбль 5 ConvNeXt Tiny, TTA | **0.98584** | Лучший полностью автоматический результат |
| V3 | ViT Base + ConvNeXt (смешивание вероятностей) | 0.98349 | Не улучшил V2 |
| V4 | V2 + ручная проверка тестовых изображений | **1.00000** | 96 проверенных вручную решений; 15 реальных замен |

V2 кросс-валидация: OOF Macro-F1 примерно **0.98205** (50 ошибок на 2915 изображениях). Это отдельная метрика, не Kaggle Public F1. Финальное место в соревновании — **3-е**, но полный финальный Private Score в этих локальных файлах отсутствует.

**Не называйте V4 «моделью с F1=1.0»**: это F1 файла с ручными правками на публичной части теста.

## Как преподавателю просмотреть работу

1. Посмотреть `notebooks/01_train_convnext.ipynb` → `02_five_fold_convnext.ipynb`: обучение и выбор моделей.
2. Посмотреть `train.py`, `common.py`, `predict.py`: конкретная архитектура, аугментации, loss, scheduler, TTA и усреднение вероятностей.
3. Посмотреть `notebooks/03_vit_convnext.ipynb`: неудачный эксперимент с другой архитектурой.
4. Посмотреть `notebooks/04_review_and_manual_corrections.ipynb` и `results/manual_15_changes.csv`: отдельно задокументированный ручной этап.
5. Воспроизвести **финальный CSV без GPU** командой `python reproduce_manual_submission.py` (требуется только `pandas`).
6. Для полноценного inference скачать веса `.pt` из **Kaggle Notebook V2 → Version → Output → checkpoints/** и изображения из датасета, затем использовать `predict.py` (см. ниже).

## Зависимости и запуск

Python 3.11 или 3.12, `torch`, `torchvision`, `timm` и остальные зависимости из `requirements.txt`. Для обучения нужен GPU; инференс возможен на CPU, но медленнее.

В терминале VS Code **из папки `onepiece_kaggle`** (команды ниже создают отдельное окружение внутри этой папки, если оно необходимо):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce_manual_submission.py
.\.venv\Scripts\python.exe inspect_checkpoints.py
```

Если VS Code открыт из `spbu_dl_2026` и виртуальное окружение `.venv` находится именно в корне `spbu_dl_2026`, для проверки без смены папки используйте:

```powershell
.\.venv\Scripts\python.exe kaggle\onepiece_kaggle\reproduce_manual_submission.py
```

Для обучения и инференса перейдите `cd kaggle\onepiece_kaggle`, но Python запускайте как `..\..\.venv\Scripts\python.exe` (либо выберите нужный интерпретатор в VS Code). Python-скрипты для обучения и inference работают с `data` относительно текущей рабочей директории. Сам `reproduce_manual_submission.py` независим от рабочей папки.

### Как заново получить автоматические предсказания V2

Потребуются **все пять** `.pt` файлов `convnext_tiny_fb_in22k_ft_in1k_fold0.pt` ... `fold4.pt` (названия проверяйте по фактическим файлам Kaggle; если отличаются, используйте реальные имена), а также подготовленная папка `data/test/` и CSV `data/test_manifest.csv`, `data/train_folds.csv`, `data/labels.json`. В `data/train/` нужны изображения, если требуется воспроизвести проверку точных дубликатов, а также для обучения.

```powershell
.\.venv\Scripts\python.exe predict.py --data-dir data --checkpoints checkpoints/convnext_tiny_fb_in22k_ft_in1k_fold0.pt checkpoints/convnext_tiny_fb_in22k_ft_in1k_fold1.pt checkpoints/convnext_tiny_fb_in22k_ft_in1k_fold2.pt checkpoints/convnext_tiny_fb_in22k_ft_in1k_fold3.pt checkpoints/convnext_tiny_fb_in22k_ft_in1k_fold4.pt --batch-size 16 --workers 0 --output outputs/submission_retrained_inference.csv
```

> **Оговорка:** `predict.py` воспроизводит стандартный ансамбль с TTA и проверкой точных совпадений; для побайтового совпадения с историческим CSV V2 важны совпадение изображений после подготовки, контроль фолдов и точные параметры запуска Kaggle V2 Notebook. Исторический V2 CSV сохранён в `results/`.

Чтобы воспроизвести ручной этап V4:

```powershell
.\.venv\Scripts\python.exe reproduce_manual_submission.py
```

Результат: `outputs/submission_recreated.csv`. Скрипт сравнит его с архивным `results/submission_v4_manual.csv` и сообщит `CHECK OK`, если они идентичны.

## Где взять изображения и веса

- **Изображения:** опубликованы организатором соревнования Kaggle; исходные ZIP и локальные оптимизированные изображения не включены в репозиторий. Требуется доступ к соответствующему Kaggle Dataset и соблюдение его условий использования. Для повторения именно Kaggle-обучения использовался приватный пользовательский Dataset `onepiece-gpu-ready`.
- **Веса V2:** хранятся в сохранённой версии Kaggle Notebook V2, в папке Output → `checkpoints/`. Их нужно скачать и положить в `checkpoints/`. Здесь их пока нет.
- **Результаты:** итоговые CSV V2 и V4 уже включены в `results/` и доступны без Kaggle.

Обязательно добавьте в этот README ссылку на публичный Kaggle Notebook или иной доступный преподавателю источник весов. Если этот датасет приватный, преподаватель не сможет открыть его без предоставления доступа.

## Дополнительная собственная архитектура

`small_model.py` содержит самостоятельно реализованную компактную CNN (~469 тысяч параметров, ориентировочно 1.97 МБ при пробном сохранении). `train_small.py` обучает её с нуля. **Нет подтверждения, что именно эта CNN участвовала в лучших отправках:** V2 была ансамблем предобученных ConvNeXt.

## Ограничения и добросовестность

- Публичная и приватная части Kaggle оцениваются отдельно; Public Score сам по себе не гарантирует такой же Private Score.
- В V4 были использованы ответы, вручную установленные при просмотре тестовых изображений. Необходимо проверить правила соревнования и требования преподавателя к такой процедуре.
- Train/test могут содержать похожие или идентичные изображения; код учитывает это и разбиение на группы.
- Отчёты по валидации и checkpoint-файлы V2/V3 не лежат в текущем ZIP, если они не были отдельно скачаны из Kaggle. Добавьте их при необходимости.
