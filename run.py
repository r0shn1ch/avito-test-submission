import argparse
import gc
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("POLARS_MAX_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import polars as pl
import torch

from dataset import cache_dir, download, layout, pack, prepare, subset
from features import build_current, prepare_text
from model import export, fit, predict
from neighbors import build_context, estimate_interval


def quality(frame, predictions, train):
    g, y = layout(frame), frame["target"].to_numpy()

    def clean(col):
        return (col.fill_null("").str.to_lowercase().str.replace_all("ё", "е")
                .str.replace_all("[^а-яa-z0-9]+", " ").str.strip_chars())

    past = pl.concat([pl.read_parquet(p, columns=["query", "item_id"]) for p in train.values()])
    queries = clean(frame["query"].gather(g.start))
    unseen = ~queries.is_in(clean(past["query"]).unique().implode()).to_numpy()
    seen = frame["item_id"].is_in(past["item_id"].unique().implode()).to_numpy()
    new_items = g.total(seen.astype(int)) == 0
    table = []
    for name, scores in predictions.items():
        metric = g.ndcg(y, scores)
        order = np.argsort(g.matrix(-scores, np.inf), axis=1, kind="stable")[:, :10]
        top = np.take_along_axis(g.matrix(y), order, axis=1)
        table.append(dict(model=name, ndcg=metric.mean(), hit_at_10=(top > 0).any(1).mean(),
                          contact_recall=(top == 3).sum() / max(1, (y == 3).sum()),
                          new_queries=metric[unseen].mean(), new_items=metric[new_items].mean()))
    print(f"{g.n:,} выдач, {unseen.sum():,} с новым запросом, {new_items.sum():,} со всеми новыми товарами")
    result = pl.DataFrame(table)
    print(result)
    return result


def validate(cache, train, bounds, device, threads, output, gap=0):
    day = max(train)
    previous = {d: path for d, path in train.items() if d < day-gap}
    frame = subset(pl.read_parquet(train[day]))
    build_context(cache, {day: train[day]}, bounds, parts=3)
    model = fit(cache, previous, device, threads)
    preds = {"pctr": frame["pctr"].to_numpy(), **predict(cache, day, model, threads)}
    preds["sparse"] = predict(cache, day, model, threads, parts=3)["batch"]
    result = quality(frame, preds, previous)
    output.mkdir(parents=True, exist_ok=True)
    result.write_csv(output / f"validation_gap{gap}.csv")
    return result


def make_data(data, root, device, with_test=True, batch=True):
    cache = cache_dir(data, root)
    train_days, test_days = prepare(data, cache)
    train = {d: cache / f"train_{d}.parquet" for d in train_days}
    test = {d: cache / f"test_{d}.parquet" for d in test_days}
    files = {**train, **test} if with_test else train
    torch.set_num_threads(3)
    prepare_text(cache, files, device)
    build_current(cache, files)
    bounds = None
    if batch:
        first = pl.read_parquet(train[min(train)]).drop("target")
        bounds = estimate_interval(first)
        del first
        build_context(cache, files, bounds)
    return cache, train, test, bounds


def make_submission(cache, train, test, data, output, device, threads=8, batch=True):
    models = fit(cache, train, device, threads, batch)
    export(cache, test, models, data, output, threads)
    del models
    gc.collect()
    if batch:
        pack(data, output)
    pack(data, output / "current_only")


def main():
    parser = argparse.ArgumentParser(description="Ранжирование объявлений Авито")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--download", action="store_true", help="Загрузить недостающие исходные файлы")
    parser.add_argument("--validate", action="store_true", help="Только проверка на последнем дне")
    parser.add_argument("--gap", type=int, default=0, choices=(0, 1))
    parser.add_argument("--current-only", action="store_true", help="Прогноз без других выдач дня")
    args = parser.parse_args()
    if args.download:
        download(args.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство", device)
    cache, train, test, bounds = make_data(
        args.data, args.cache, device, with_test=not args.validate,
        batch=args.validate or not args.current_only
    )
    if args.validate:
        validate(cache, train, bounds, device, args.threads, args.output, args.gap)
    else:
        make_submission(cache, train, test, args.data, args.output, device, args.threads,
                        batch=not args.current_only)


if __name__ == "__main__":
    main()
