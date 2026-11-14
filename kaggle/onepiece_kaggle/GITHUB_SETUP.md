# Как добавить проект в существующий репозиторий из VS Code

Текущая структура на компьютере: `C:\Users\annap\VSCode\python\spbu_dl_2026\kaggle\onepiece_kaggle\`.

## 1. Перенести файлы

1. Сохраните резервную копию существующей папки `onepiece_kaggle` (на случай, если локальные скрипты были изменены).
2. Распакуйте скачанный ZIP.
3. Содержимое каталога **`onepiece_kaggle` из архива** скопируйте в существующий `spbu_dl_2026\kaggle\onepiece_kaggle`. Разрешите объединение папок; при необходимости сравните одноимённые `.py` перед перезаписью.
4. Не удаляйте локальные `data/train`, `data/test`, `raw` или скачанные `checkpoints`: в пакете их **нет**, а `.gitignore` специально не включает их в Git.

## 2. Проверить в VS Code

Откройте терминал в папке `spbu_dl_2026`, затем:

```powershell
# Из корня spbu_dl_2026, где уже лежит твоя .venv:
.\.venv\Scripts\python.exe kaggle\onepiece_kaggle\reproduce_manual_submission.py
```

Если нет `.venv`, можно выполнить `python reproduce_manual_submission.py` (если установлен `pandas`). Должно быть `reviewed: 96`, `actual changes: 15`, `CHECK OK`.

## 3. Отправить исходники на GitHub

В терминале в **корне уже существующего Git-репозитория** `spbu_dl_2026`:

```powershell
git status
git add kaggle/onepiece_kaggle
git status
git commit -m "Add One Piece Kaggle DL project and experiment results"
git push
```

Если это первая отправка этой ветки и `git push` попросит upstream, используйте команду, предложенную Git. Если вы обычно публикуете через вкладку Source Control в VS Code, можно сделать `Stage Changes → Commit → Sync Changes` вместо терминала.

Проверьте на GitHub, что открываются `README.md`, `notebooks/` и `results/`.

## 4. Обученные веса .pt — отдельно

**Не делайте обычный `git add checkpoints/*.pt`:** один checkpoint ConvNeXt весит около 106 МБ, а GitHub блокирует обычные файлы от 100 МБ. Возможны два пути:

**Рекомендуется для преподавателя:** оставить `.pt` в Kaggle Notebook Output (или публичном хранилище моделей, если разрешено) и разместить ссылку в README. Убедиться, что преподавателю доступен этот Notebook / Dataset.

**Если обязательно нужны .pt именно в GitHub:** установить Git LFS, проверить квоту аккаунта, затем:

```powershell
git lfs install
git add kaggle/onepiece_kaggle/.gitattributes
git add -f kaggle/onepiece_kaggle/checkpoints/*.pt
git lfs ls-files
git commit -m "Add ConvNeXt weights with Git LFS"
git push
```

PowerShell и Git могут по-разному обрабатывать `*.pt`; при проблемах указывайте каждый путь к `.pt` явно. Большие файлы в репозиторий по умолчанию не добавляются. Git LFS расходует квоту на хранение и скачивания. Проверяйте `git status` до коммита.

## 5. Что обязательно скачать с Kaggle, если нужен полностью автономный проект

1. Notebook V2 → **Version / Output → checkpoints/**: пять `.pt` моделей (fold0–fold4).
2. По возможности **`cv_summary.csv`, `cv_oof_predictions.csv`, `cv_validation_errors.csv`**, чтобы преподаватель видел результат валидации.
3. При желании V3 → `v3_blend_cv_scores.csv`, чтобы показать неудачный эксперимент.
4. Оптимизированные изображения из `onepiece-gpu-ready` при необходимости локального inference. В GitHub публиковать их без проверки прав не надо.

Складывайте дополнительные таблицы в `results/`, веса в `checkpoints/`, изображения в `data/train` и `data/test`. Таблицы можно коммитить, веса лучше предоставить через Kaggle / Git LFS, изображения в репозитории не нужны.
