import gc
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import torch
from catboost import CatBoostClassifier
from torch import nn
from torch.nn import functional as F

from dataset import KEYS, layout, subset


def normalize_fit(x):
    # В ценах и счётчиках есть длинный хвост, в истории много нулей.
    rng = np.random.default_rng(13)
    sample = x[rng.choice(len(x), min(32768, len(x)), replace=False)]
    med = np.median(sample, axis=0)
    scale = np.ones_like(med)
    for k, col in enumerate(np.abs(sample-med).T):
        if col.any():
            scale[k] = np.median(col[col > 0])
    z = np.arcsinh((sample - med) / scale)
    return med, scale, z.mean(0), z.std(0).clip(.22)


def transform(x, stats):
    med, scale, mean, std = stats
    a = np.array(x, dtype=np.float32, order="C", copy=True)
    a -= med
    a /= scale
    np.arcsinh(a, out=a)
    a -= mean
    a /= std
    np.clip(a, -5, 5, out=a)
    return torch.from_numpy(a)


class RankNet(nn.Module):
    def __init__(self, width, hidden=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Dropout(.2),
            nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.residual = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
        self.out = nn.Sequential(nn.Dropout(.2), nn.Linear(hidden, 1))
        self.linear = nn.Linear(width, 1)

    def forward(self, x):
        a = self.layers(x)
        return (self.out(a + self.residual(a)) + self.linear(x)).squeeze(-1)


def fit_nets(x, g, y, device, seeds=(21, 52, 84), epochs=7, batch=128):
    stats = normalize_fit(x)
    data = transform(x, stats).to(device)
    rows = torch.as_tensor(g.matrix(np.arange(len(y)), -1), device=device)
    gains = y / g.ideal(y)[g.row]
    target = torch.as_tensor(g.matrix(gains.astype("f")), device=device)
    nets = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = RankNet(x.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), weight_decay=.02)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=.002, epochs=epochs, steps_per_epoch=(g.n+batch-1)//batch,
            pct_start=.15, div_factor=4, final_div_factor=10
        )
        for _ in range(epochs):
            order = rng.permutation(g.n)
            for start in range(0, g.n, batch):
                ids = order[start:start+batch]
                width = int(g.size[ids].max())
                idx = rows[ids, :width]
                logits = model(data[idx]).masked_fill(idx < 0, -1e4)
                # У товара вес target / IDCG его выдачи. Пустые места маскируются.
                loss = -(target[ids, :width] * F.log_softmax(logits, dim=1)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                schedule.step()
        nets.append(model.eval())
    return stats, nets


@torch.inference_mode()
def predict_nets(fitted, x):
    stats, models = fitted
    device = next(models[0].parameters()).device
    out = []
    for block in transform(x, stats).split(16384):
        t = block.to(device)
        out.append(torch.stack([m(t) for m in models]).mean(0).cpu().numpy())
    return np.concatenate(out)


def fit_tree(x, g, y, threads):
    weight = 1 / g.ideal(y)[g.row]
    weight = weight / weight.mean() * np.maximum(1, y)
    tree = CatBoostClassifier(iterations=300, depth=6, learning_rate=.08, l2_leaf_reg=4,
                              border_count=96, random_seed=72, thread_count=threads,
                              allow_writing_files=False, verbose=False)
    return tree.fit(x, y > 0, sample_weight=weight)


def fit_listwise(x, g, y, threads):
    gains = y / g.ideal(y)[g.row]
    mass = g.total(gains)[g.row]

    def objective(pred, dataset):
        exp = np.exp(pred - np.maximum.reduceat(pred, g.start)[g.row])
        p = exp / g.total(exp)[g.row]
        return mass * p - gains, mass * p * (1 - p)

    params = dict(objective=objective, metric="None", num_leaves=31, learning_rate=.08,
                  min_data_in_leaf=200, max_bin=95, lambda_l2=2, feature_fraction=.8,
                  bagging_fraction=.9, bagging_freq=1, force_col_wise=True, seed=72,
                  num_threads=threads, verbosity=-1)
    return lgb.train(params, lgb.Dataset(x, y, group=g.size), num_boost_round=130)


def fit_adjustment(pairs, y, threads):
    # Распределение изменений pctr отличается по дням.
    base = pairs["prior"]
    extended = np.column_stack((base, pairs["extra"]))
    label = y[pairs["rows"]] > 0
    models = []
    for x in (base, extended):
        ds = lgb.Dataset(x, label=label)
        params = dict(objective="binary", num_leaves=12, min_data_in_leaf=35,
                      lambda_l2=2, max_bin=80, learning_rate=.07, feature_fraction=.82,
                      bagging_fraction=.9, bagging_freq=1, force_col_wise=True,
                      num_threads=threads, verbosity=-1)
        models.append([lgb.train(dict(params, seed=s), ds, num_boost_round=120)
                       for s in (19, 37, 51)])
    return models


def adjustment(models, pairs, n, threads):
    keep = pairs["selected"]
    result = np.zeros(n)
    if not keep.any():
        return result
    base = pairs["prior"][keep]
    extended = np.column_stack((base, pairs["extra"][keep]))
    logits = []
    for group, x in zip(models, (base, extended)):
        logits.append(np.mean([m.predict(x, raw_score=True, num_threads=threads)
                               for m in group], axis=0))
    result[pairs["idx"][keep]] = logits[1] - logits[0]
    return result


def read_x(cache, days, batch=False, parts=1, seed=123):
    base = pl.concat([pl.read_parquet(cache / f"current_{d}.parquet") for d in days])
    if batch:
        extra = pl.concat([pl.read_parquet(cache / f"context_{d}_{parts}_{seed}.parquet")
                           for d in days])
        base = base.hstack(extra)
    return base


def pair_info(cache, d, parts=1, seed=123):
    with np.load(cache / f"pairs_{d}_{parts}_{seed}.npz") as data:
        return dict(data)


def fit(cache, train, device, threads=8, batch=True):
    torch.set_num_threads(min(threads, 4))
    days = sorted(train)
    target = pl.concat([subset(pl.read_parquet(train[d], columns=["search_id", "target"]))
                        for d in days])
    g, y = layout(target), target["target"].to_numpy()
    current = read_x(cache, days)
    independent = [k for k in current.columns if not k.startswith(
        ("pctr", "p_", "similar_click", "click_advantage"))]
    print(f"Обучение на днях {days} | {g.n:,} выдач с действием", flush=True)
    models = {"cols": independent}
    print("Текст, цена и история без pctr", flush=True)
    models["intent"] = fit_nets(current.select(independent).to_numpy(), g, y, device)
    x = current.to_numpy()
    del current
    print("Текущая выдача", flush=True)
    models["current"] = fit_nets(x, g, y, device)
    models["tree"] = fit_tree(x, g, y, threads)
    del x
    gc.collect()
    torch.cuda.empty_cache()
    if batch:
        print("Пакетный прогноз", flush=True)
        x = read_x(cache, days, batch=True).to_numpy()
        models["batch"] = fit_nets(x, g, y, device)
        models["cat"] = fit_tree(x, g, y, threads)
        models["lgb"] = fit_listwise(x, g, y, threads)
        del x
        gc.collect()
        last = days[-1]
        raw_labels = pl.read_parquet(train[last], columns=["target"])["target"].to_numpy()
        models["adjust"] = fit_adjustment(pair_info(cache, last), raw_labels, threads)
    print("Обучение завершено", flush=True)
    return models


def predict(cache, day, models, threads=8, parts=1, seed=123):
    features = read_x(cache, [day])
    intent = predict_nets(models["intent"], features.select(models["cols"]).to_numpy())
    x = features.to_numpy()
    now = predict_nets(models["current"], x)
    tree = models["tree"].predict(x, prediction_type="RawFormulaVal", thread_count=threads)
    scores = {"current": (intent + now + tree) / 3}
    if "batch" in models:
        x = read_x(cache, [day], True, parts, seed).to_numpy()
        net = predict_nets(models["batch"], x)
        cat = models["cat"].predict(x, prediction_type="RawFormulaVal", thread_count=threads)
        lgb = models["lgb"].predict(x, raw_score=True, num_threads=threads)
        delta = adjustment(models["adjust"], pair_info(cache, day, parts, seed), len(x), threads)
        # Только две из четырёх оценок ещё не видели соседние выдачи.
        scores["batch"] = ((intent + delta) + (now + delta) + net + (cat + lgb) / 2) / 4
    if not all(np.isfinite(s).all() for s in scores.values()):
        raise ValueError("Есть неконечные прогнозы")
    return scores


def export(cache, test, models, data: Path, output: Path, threads):
    results = []
    for day, path in sorted(test.items()):
        print(f"Прогноз, день {day}", flush=True)
        scores = predict(cache, day, models, threads)
        keys = pl.read_parquet(path, columns=KEYS)
        results.append(keys.hstack(pl.DataFrame(scores)))
    pred = pl.concat(results)
    template = pl.read_csv(data / "sample_submission.csv", columns=KEYS,
                           schema_overrides=dict.fromkeys(KEYS, pl.String))
    aligned = template.join(pred, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(pred) != len(template) or not aligned.select(KEYS).equals(template):
        raise ValueError("Пары не совпали с шаблоном")
    for mode in scores:
        folder = output if mode == "batch" else output / "current_only"
        folder.mkdir(parents=True, exist_ok=True)
        submission = aligned.select(*KEYS, pl.col(mode).cast(pl.Float64).alias("score"))
        if submission["score"].null_count() or not submission["score"].is_finite().all():
            raise ValueError("Пропуск в ответе")
        submission.write_csv(folder / "submission.csv")
        print(folder / "submission.csv", submission.shape, flush=True)
