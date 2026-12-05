# Перенос One Piece в VS Code / GitHub

1. Скопируйте папку `01_one_piece` в `spbu_dl_2026/kaggle/`.
2. Откройте `README.md` и `MODEL_CARD.md` — там описаны обучение и результаты.
3. Главные Notebook находятся в `notebooks/`: V1, V2, V3 и V4.
4. CSV результатов есть в `results/`. Код обучения / инференса — в корне папки.
5. Веса `.pt` в комплект **не входят**: загрузите их из Kaggle Notebook V2 → сохранённая Version → Output → `checkpoints/` (пять fold0–fold4) и положите в `checkpoints/` локально. Не загружайте >100 МБ в Git без Git LFS.
6. Для проверки CSV с ручными исправлениями (не требует GPU): из этой папки запустите `python reproduce_manual_submission.py` при установленном `pandas`.
7. Перейдите в VS Code → Source Control → Stage → Commit → Sync/Push.

**Важно:** автоматическая V2 имела Public F1 0.98584. Показатель V4 Public F1 1.00000 получен после 15 ручных корректировок и не является автономным качеством нейросети. Итоговое место — третье.
