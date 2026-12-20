from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, product

import numpy as np
import polars as pl

from dataset import layout, subset
from features import Features, Phrase, values


def pairs(df, g, part):
    # Это приближённая связь, совпадение счётчиков не гарантирует одного покупателя.
    code = df.select(pl.struct("item_id", "user_known", "user_views_7d")
                     .rank("dense")).to_series().to_numpy()
    key = code.astype(np.int64) + len(df) * part[g.row].astype(np.int64)
    order = np.lexsort((values(df, "user_logcat_hours_since_view"),
                        values(df, "item_age_days"), key))
    same = np.diff(key[order]) == 0
    return order[:-1][same], order[1:][same]


def estimate_interval(df):
    """Интервал с обратным порядком pctr на повторных показах."""
    g = layout(df)
    i, j = pairs(df, g, np.zeros(g.n, int))
    p = values(df, "pctr")
    idx = np.random.default_rng(42).permutation(np.flatnonzero(p[i] != p[j]))
    if not len(idx):
        return 0., 0.
    a, b = p[i[idx]], p[j[idx]]
    eps = np.median(np.abs(a - b)) / 4

    def cost(interval):
        left, right = interval
        # Расстояние меняется, только если одна из оценок попала внутрь.
        mask = ((a >= left) & (a < right)) ^ ((b >= left) & (b < right))
        old = np.abs(a[mask] - b[mask])
        new = np.abs(a[mask] + b[mask] - left - right)
        return np.log((eps + new) / (eps + old)).sum()

    full = a, b
    a, b = a[:10000], b[:10000]
    left, right = min(combinations(np.linspace(0, 1, 101), 2), key=cost)
    a, b = full
    step = .01
    for _ in range(5):
        d = np.linspace(-step, step, 7)
        left, right = min(product(left + d, right + d), key=cost)
        step /= 3
    return (left, right) if cost((left, right)) < 0 and left < right else (0., 0.)


def repeat_features(df, keep, bounds, parts=1, seed=123):
    if "target" in df.columns:
        raise ValueError("Для признаков нужна таблица без меток")
    g = layout(df)
    part = np.random.default_rng(seed).permutation(g.n) % parts
    i, j = pairs(df, g, part)
    order = i.argsort()
    i, j = i[order], j[order]
    p = values(df, "pctr")
    age = values(df, "item_age_days") * 86400
    query = df["query"].fill_null("").rank("dense").to_numpy()
    price = np.log1p(values(df, "price"))
    prev = np.arange(len(df))
    nxt = prev.copy()
    prev[j] = i
    nxt[i] = j
    a = Features(g)
    a.relative("pctr", p, details=True)
    a.relative("price", price)
    a.relative("age", np.log1p(age / 86400))
    a.add("size", a.n)
    a.add("p_ratio", p / np.maximum(a.mean(p), 1e-6))
    for k in ("user_item_views_7d", "user_views_7d", "user_known", "user_logcat_views_7d"):
        a.add(k, values(df, k))
    a.add("budget", np.abs(values(df, "price_vs_user_logcat_median_7d")))
    for k in ("query", "title"):
        a.add(k + "_len", df[k].fill_null("").str.len_chars().to_numpy())

    # Несколько общих товаров позволяют отделить изменение всей выдачи.
    pair = g.row[i].astype(np.int64) * g.n + g.row[j]
    _, idx, counts = np.unique(pair, return_inverse=True, return_counts=True)
    common = counts[idx]

    def other(x):
        total = np.bincount(idx, weights=x)[idx]
        return (total - x) / np.maximum(1, common - 1)

    def highest(x):
        peak = np.full(len(counts), -np.inf)
        np.maximum.at(peak, idx, x)
        return peak[idx]

    def median(x):
        return pl.DataFrame({"id": idx, "x": x}).select(
            pl.col("x").median().over("id")).to_series().to_numpy()

    left, right = bounds
    corrected = np.where((p >= left) & (p < right), left + right - p, p)
    delta = p[j] - p[i]
    change = corrected[j] - corrected[i]
    avg = other(delta)
    stdev = np.sqrt(np.maximum(other(delta**2) - avg**2, 0))
    ratio = delta / (p[i] + .025)
    centered = change - median(change)
    dt = age[j] - age[i]
    new = dict(
        present=np.ones(len(i)), seconds=dt, same_query=query[i] == query[j],
        common=common, diff=delta, absdiff=np.abs(delta), ratio=ratio,
        mean_other=avg, std_other=stdev, mean_abs=other(np.abs(delta)),
        shift=delta-avg, scaled=(delta-avg)/(stdev+.002),
        ratio_shift=ratio-other(ratio), abs_shift=np.abs(delta)-other(np.abs(delta)),
        max_gap=delta-highest(delta), min_gap=-delta-highest(-delta),
        max_abs_gap=np.abs(delta)-highest(np.abs(delta)),
        change=change, centered=centered, log_ratio=np.log((corrected[j]+.001)/(corrected[i]+.001))
    )

    # Отдельная модель для повторов обучается и на выдачах без действий.
    baseline = {k: v[i] for k, v in a.data.items()}
    baseline["prev_diff"] = p[i] - p[prev[i]]
    baseline["prev_seconds"] = age[i] - age[prev[i]]
    baseline["prev_seen"] = prev[i] != i
    extra = dict(
        **new, next_p=p[j], next_cal=corrected[j], first_cal=corrected[i],
        previous=corrected[i]-corrected[prev[i]], following=corrected[nxt[j]]-corrected[j],
        recovery=corrected[j]-corrected[prev[i]], two_steps=corrected[nxt[j]]-corrected[i],
        seconds_next=age[nxt[j]]-age[j], typical_dt=median(dt),
        typical_change=median(change), mad=median(np.abs(centered)),
        common_share=common/a.n[i], next_share=common/a.n[j],
        next_rank=a.data["pctr_rank"][j], next_std=a.data["pctr_std"][j],
        ratio_change=a.data["p_ratio"][j]-a.data["p_ratio"][i],
        next_length=a.n[j], changed=other((change != 0).astype(float)),
        max_centered=np.abs(centered)-highest(np.abs(centered))
    )
    prior = np.column_stack(list(baseline.values())).astype("f")
    context = np.column_stack(list(extra.values())).astype("f")

    c = Features(layout(df.filter(keep)))
    buf = np.zeros(len(df), dtype=np.float32)
    for prefix, rows, columns in [("after_", i, new), ("before_", j, {
        k: new[k] for k in ("present", "diff", "seconds", "shift", "scaled", "same_query")
    })]:
        for k, val in columns.items():
            buf.fill(0)
            buf[rows] = val
            c.add(prefix+k, buf[keep])
        c.add(prefix+"fraction", c.mean(c.data[prefix+"present"]))
        c.add(prefix+"maxdiff", c.maximum(c.data[prefix+"diff"]))
    return c.frame(), (i, prior, context), (g, part, i, j)


def links(df, queries, group, bucket, i, j):
    loc = values(df, "location_id")[group.start]
    views = values(df, "user_views_7d")[group.start]
    known = values(df, "user_known")[group.start]
    category = values(df, "category")[group.start]
    counts = values(df, "user_logcat_views_7d")
    budget = values(df, "user_logcat_median_view_price_7d")
    hours = values(df, "user_logcat_hours_since_view")
    age = values(df, "item_age_days")
    main = group.start.copy()
    for k in np.flatnonzero(np.maximum.reduceat(counts, main) != np.minimum.reduceat(counts, main)):
        vals = counts[main[k]:main[k]+group.size[k]]
        mode = Counter(vals.tolist()).most_common(1)[0][0]
        main[k] += np.argmax(vals == mode)
    same_profile = defaultdict(list)
    for k, row in enumerate(main):
        key = (bucket[k], views[k], known[k], loc[k], category[k])
        detail = (counts[row], budget[row]) if counts[row] else (queries[k],)
        same_profile[key + detail].append(k)
    around = [dict() for _ in range(group.n)]
    for searches in same_profile.values():
        for a in searches:
            for b in searches:
                if a != b:
                    dt = (hours[main[b]] - hours[main[a]]) * 3600 if counts[main[a]] else np.nan
                    around[a][b] = dt
    shifts = defaultdict(list)
    for a, b, d in zip(group.row[i].tolist(), group.row[j].tolist(), (age[j]-age[i]).tolist()):
        shifts[a, b].append(d)
    for (a, b), delta in shifts.items():
        if len(delta) == 1 and (loc[a] != loc[b] or (not views[a] and queries[a] != queries[b])):
            continue
        dt = np.median(delta) * 86400
        around[a][b], around[b][a] = dt, -dt
    return around


def neighbor_features(df, keep, info):
    g, bucket, i, j = info
    queries = df["query"].fill_null("").gather(g.start).to_list()
    titles = df["title"].fill_null("").to_list()
    ids = df["item_id"].rank("dense").to_numpy()
    lp = np.log1p(values(df, "price"))
    neighbors = links(df, queries, g, bucket, i, j)
    c = Features(layout(df.filter(keep)))
    names = ("count", "seconds", "changes", "extra", "coverage", "copies", "distance",
             "outside", "density", "lift", "band", "word_lift", "new_items", "shift")
    out = {k: np.zeros(keep.sum(), dtype="f") for k in names}

    @lru_cache(maxsize=60000)
    def terms(t):
        return Phrase(t).stems

    for start, k in zip(c.g.start, np.flatnonzero(keep[g.start])):
        close = neighbors[k]
        if not close:
            continue
        selected = sorted(close, key=lambda a: abs(close[a]) if np.isfinite(close[a]) else np.inf)[:8]
        s = slice(g.start[k], g.start[k] + g.size[k])
        rows = slice(start, start + g.size[k])
        out["count"][rows] = len(close)
        out["seconds"][rows] = min((abs(close[a]) for a in selected if np.isfinite(close[a])), default=-1)
        query = terms(queries[k])
        docs = [terms(t) for t in titles[s]]
        alternatives = [terms(queries[a]) for a in selected if queries[a] != queries[k]]
        if alternatives:
            extra = set.union(*alternatives) - query
            out["changes"][rows] = len(alternatives)
            out["extra"][rows] = [len(w & extra) for w in docs]
            out["coverage"][rows] = [max(len(w & q) / max(1, len(q)) for q in alternatives) for w in docs]
        other = np.concatenate([np.arange(g.start[a], g.start[a]+g.size[a]) for a in selected])
        freq = Counter(ids[other].tolist())
        out["copies"][rows] = [freq[v] for v in ids[s].tolist()]
        items = set(ids[s].tolist())
        fresh = [a for a in other if ids[a] not in items and lp[a] > 0]
        if not fresh:
            continue
        out["new_items"][rows] = len(fresh)
        price = lp[s]
        new = lp[fresh]
        low, med, high = np.quantile(new, [.15, .5, .85])
        out["distance"][rows] = np.abs(price - med)
        out["band"][rows] = high-low
        out["shift"][rows] = med-np.median(price)
        out["outside"][rows] = np.maximum(price-high, low-price)
        density = np.exp(-3 * np.abs(price[:, None]-new)).mean(1)
        base = np.exp(-3 * np.abs(price[:, None]-price)).mean(1)
        out["density"][rows] = density
        out["lift"][rows] = np.log((density+.01)/(base+.01))
        before = Counter(w for doc in docs for w in doc)
        after = Counter(w for a in fresh for w in terms(titles[a]))
        word_lift = {w: np.log((1+after[w])/(1+len(fresh))) - np.log((1+before[w])/(1+len(docs)))
                     for w in before}
        out["word_lift"][rows] = [sum(word_lift[w] for w in d-query) / max(1, len(d-query)) for d in docs]
    for k, v in out.items():
        if k in ("extra", "coverage", "distance", "density", "lift", "word_lift"):
            c.relative("near_" + k, v)
        else:
            c.add("near_" + k, v)
    return c.frame()


def build_context(cache, files, bounds, parts=1, seed=123):
    for day, path in files.items():
        suffix = f"{day}_{parts}_{seed}"
        dest = cache / f"context_{suffix}.parquet"
        meta = cache / f"pairs_{suffix}.npz"
        if dest.exists() and meta.exists():
            continue
        df = pl.read_parquet(path)
        active = subset(df)["search_id"].unique()
        keep = df["search_id"].is_in(active.implode()).to_numpy()
        plain = df.drop("target", strict=False)
        rpt, (rows, prior, extra), info = repeat_features(plain, keep, bounds, parts, seed)
        near = neighbor_features(plain, keep, info)
        rpt.hstack(near).write_parquet(dest)
        idx = np.cumsum(keep)[rows] - 1
        np.savez(meta, prior=prior, extra=extra, rows=rows, selected=keep[rows], idx=idx)
        print(f"Контекст, день {day} | {parts} ч. | {len(rows):,} повторов", flush=True)
