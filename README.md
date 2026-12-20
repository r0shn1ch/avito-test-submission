# Ранжирование объявлений Авито

Запуск из корня проекта на Python 3.12

```bash
python -m pip install -r requirements.txt
python run.py --download
```

Скрипт скачает данные, обучит модели и сохранит прогноз в `output/submission.csv`.
Для отправки нужен весь текст из `output/submission-top10.txt`.

Проверка NDCG@10 на последнем дне — `python run.py --download --validate`.
