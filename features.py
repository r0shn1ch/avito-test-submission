import gc
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from math import log
from pathlib import Path

import numpy as np
import polars as pl
import Stemmer
import torch
from anyascii import anyascii
from rapidfuzz import fuzz
from rapidfuzz.distance import LCSseq
from scipy.special import softmax
from torch.nn.functional import normalize
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from dataset import layout, subset


WORDS = re.compile(r"[a-zа-я]+|\d+")
RUSSIAN = Stemmer.Stemmer("russian")


@lru_cache(maxsize=150_000)
def stem(word):
    if "а" <= word[0] <= "я":
        return anyascii(RUSSIAN.stemWord(word)).strip("'") or word
    return word


class Phrase:
    def __init__(self, value):
        text = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
        words = WORDS.findall(text.replace("[скрыто]", " "))
        self.text = " ".join(words)
        self.length = len(value)
        self.raw = set(words)
        self.latin = sum("a" <= w[0] <= "z" for w in words)
        self.numbers = {w for w in words if w.isdecimal()}
        self.keys = tuple(stem(w) for w in words)
        self.stems = set(self.keys)
        joined = "".join(self.keys)
        self.trigrams = {joined[i:i+3] for i in range(len(joined) - 2)}


def ratio(a, b):
    return a / b if b else 0.


def compare(q, t, df, weights, n):
    common = q.stems & t.stems
    exact = len(q.raw & t.raw)
    nums = len(q.numbers & t.numbers)
    words = len(common)
    return {
        "q_len": q.length, "t_len": t.length,
        "q_words": len(q.keys), "t_words": len(t.keys), "t_latin": t.latin,
        "q_numbers": len(q.numbers), "t_numbers": len(t.numbers),
        "t_digits": sum(map(len, t.numbers)),
        "inside": bool(q.text) and q.text in t.text,
        "starts": bool(q.text) and t.text.startswith(q.text),
        "identical_first": bool(q.keys and t.keys and q.keys[0] == t.keys[0]),
        "word_recall": ratio(exact, len(q.raw)),
        "word_precision": ratio(exact, len(t.raw)),
        "word_share": ratio(exact, len(q.raw | t.raw)),
        "stem_recall": ratio(words, len(q.stems)),
        "stem_share": ratio(words, len(q.stems | t.stems)),
        "number_recall": ratio(nums, len(q.numbers)),
        "number_conflict": bool(q.numbers and t.numbers and not nums),
        "number_extra": len(t.numbers) - nums,
        "char_recall": ratio(len(q.trigrams & t.trigrams), len(q.trigrams)),
        "edit": fuzz.ratio(q.text, t.text),
        "substring": fuzz.partial_ratio(q.text, t.text),
        "ordered": ratio(LCSseq.similarity(q.keys, t.keys), len(q.keys)),
        "common_in_list": ratio(sum(df[w] for w in t.stems), len(t.stems) * n),
        "list_specific": sum(df[w] == 1 for w in t.stems),
        "idf_total": sum(weights[w] for w in q.keys if w in common),
        "rarest_hit": min((df[w] for w in common), default=n + 1) / n,
    }


def lexical_features(frame, c):
    queries = frame["query"].fill_null("").to_list()
    titles = frame["title"].fill_null("").to_list()
    cols = {}
    for start, n in zip(c.g.start.tolist(), c.g.size.tolist()):
        q = Phrase(queries[start])
        docs = [Phrase(t) for t in titles[start:start+n]]
        df = Counter(w for t in docs for w in t.stems)
        weights = {w: log((n + 1.) / (df[w] + .5)) for w in q.stems}
        for i, t in enumerate(docs, start):
            row = compare(q, t, df, weights, n)
            if not cols:
                cols = {k: np.empty(len(frame), dtype=np.float32) for k in row}
            for k, v in row.items():
                cols[k][i] = v
    for name, x in cols.items():
        if name in {"idf_total", "t_len", "stem_share", "stem_recall", "char_recall", "common_in_list"}:
            c.relative(name, x)
        else:
            c.add(name, x)


MODELS = {
    "e5": ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    "bge": ("BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"),
}


def load_model(name, device):
    repo, rev = MODELS[name]
    loader = AutoModel if name == "e5" else AutoModelForSequenceClassification
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = loader.from_pretrained(repo, revision=rev, use_safetensors=True, dtype=dtype)
    return tokenizer, model.to(device).eval()


@torch.inference_mode()
def encode(name, tokenizer, model, texts, batch_size):
    # При близкой длине строк меньше памяти уходит на padding.
    lens = [len(t) if name == "e5" else len(t[0]) + len(t[1]) for t in texts]
    order = np.argsort(lens, kind="stable")
    if name == "e5":
        result = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    else:
        result = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True, max_length=96,
                          pad_to_multiple_of=8, return_tensors="pt").to(model.device)
        output = model(**batch)
        if name == "e5":
            summed = (output.last_hidden_state.float() * batch.attention_mask[:, :, None]).sum(1)
            values = normalize(summed)
        else:
            values = output.logits.flatten()
        result[idx] = values.float().cpu().numpy()
    return result


def text_values(frame, name, tokenizer, model, batch_size):
    queries = frame["query"].fill_null("").to_list()
    titles = frame["title"].fill_null("").to_list()
    if name == "e5":
        texts = ["query: " + queries[i] for i in layout(frame).start]
        texts.extend("passage: " + title for title in titles)
    else:
        texts = list(zip(queries, titles))
    unique = list(dict.fromkeys(texts))
    positions = {t: i for i, t in enumerate(unique)}
    values = encode(name, tokenizer, model, unique, batch_size)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} вернула некорректные значения")
    return values[[positions[t] for t in texts]]


def prepare_text(cache: Path, files: dict, device):
    for name in MODELS:
        todo = {d: path for d, path in files.items() if not (cache / f"{name}_{d}.npy").exists()}
        if not todo:
            continue
        tokenizer, model = load_model(name, device)
        batch = {"bge": 256, "e5": 512}[name] if device == "cuda" else 32
        for day, path in todo.items():
            f = subset(pl.read_parquet(path))
            print(f"{name}, день {day} | {len(f):,} пар", flush=True)
            data = text_values(f, name, tokenizer, model, batch)
            tmp = cache / f"{name}_{day}.tmp.npy"
            np.save(tmp, data)
            tmp.replace(cache / f"{name}_{day}.npy")
            del f, data
            gc.collect()
            torch.cuda.empty_cache()
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def values(df, col):
    return df[col].fill_null(0).to_numpy().astype(float)


class Features:
    """Ранг и отклонения от типичного значения считаются внутри search_id."""

    def __init__(self, groups):
        self.g = groups
        self.n = groups.size[groups.row]
        self.data = {}

    def add(self, name, x):
        self.data[name] = np.asarray(x, dtype=np.float32)

    def mean(self, x):
        return self.g.total(x)[self.g.row] / self.n

    def maximum(self, x):
        return np.maximum.reduceat(x, self.g.start)[self.g.row]

    def minimum(self, x):
        return np.minimum.reduceat(x, self.g.start)[self.g.row]

    def relative(self, name, x, *, details=False, gaps=False):
        x = np.asarray(x, dtype=float)
        mean = self.mean(x)
        dev = x - mean
        sd = np.sqrt(self.mean(dev**2))
        ranks = pl.DataFrame({"value": x, "group": self.g.row}).select(
            pl.col("value").rank("average").over("group")
        ).to_series().to_numpy()
        self.add(name, x)
        self.add(name + "_z", dev / np.maximum(sd, 1e-6))
        self.add(name + "_delta", dev)
        self.add(name + "_rank", (ranks - 0.5) / self.n)
        if details:
            self.add(name + "_mean", mean)
            self.add(name + "_std", sd)
            self.add(name + "_to_high", self.maximum(x) - x)
            self.add(name + "_r_top", self.n - ranks)
        if gaps:
            g = self.g
            order = np.argsort(g.matrix(x, np.inf), axis=1, kind="stable")
            idx = order[g.row, g.col] + g.start[g.row]
            # Одинаковые значения должны давать одинаковые зазоры, независимо от item_id.
            a = x[idx]
            change = (g.col[1:] == 0) | (a[1:] != a[:-1])
            pos = np.flatnonzero(np.r_[True, change])
            diff = np.diff(a[pos], prepend=a[0])
            diff[g.col[pos] == 0] = 0
            counts = np.diff(np.r_[pos, len(a)])
            for suffix, gap in [("_gap_low", diff), ("_gap_high", np.r_[diff[1:], 0])]:
                result = np.empty_like(x)
                result[idx] = np.repeat(gap, counts)
                self.add(name + suffix, result)
        return ranks

    def frame(self):
        return pl.DataFrame(self.data)


def numeric(df, c):
    def counts(col):
        return df.select(pl.len().over("search_id", col)).to_series().to_numpy()

    c.add("size", c.n)
    for k in ("category", "user_known", "user_views_7d"):
        c.add(k, values(df, k))
    p = values(df, "pctr")
    price = values(df, "price")
    lp = np.log1p(price)
    age = np.log1p(values(df, "item_age_days"))
    c.relative("pctr", p, details=True, gaps=True)
    c.relative("price", lp, details=True, gaps=True)
    c.relative("age", age, details=True, gaps=True)
    ratio = p / np.maximum(c.mean(p), 1e-6)
    c.add("p_ratio", ratio)
    c.add("p_share", ratio / c.n)
    c.add("p_max_ratio", p / np.maximum(c.maximum(p), 1e-6))
    c.add("price_missing", price == 0)
    c.add("price_count", counts("price"))
    c.add("title_count", counts("title"))
    c.add("round_digits", sum(((price % 10**k == 0) & (price > 0)).astype(int)
                              for k in range(1, 6)))
    median = df.select(pl.when(pl.col("price") > 0).then(pl.col("price").log1p())
                       .median().over("search_id")).to_series()
    center = median.fill_null(0).to_numpy()
    c.add("price_median", center)
    c.add("price_abs_mid", np.abs(lp - center))
    for k in ("price", "age"):
        c.add("p_corr_" + k, c.mean(c.data[k + "_z"] * c.data["pctr_z"]))


def history(df, c):
    item = values(df, "user_item_views_7d")
    cat = values(df, "user_logcat_views_7d")
    hours = values(df, "user_item_hours_since_view")
    since = values(df, "user_logcat_hours_since_view")
    budget = values(df, "user_logcat_median_view_price_7d")
    diff = values(df, "price_vs_user_logcat_median_7d")
    valid = (budget > 0) & (values(df, "price") > 0)
    c.add("item_views", item)
    c.add("item_share", item / np.maximum(cat, 1))
    c.add("item_hours", hours)
    c.add("last_in_category", (item > 0) & (hours == since))
    c.add("viewed_count", c.g.total((item > 0).astype(int))[c.g.row])
    c.add("cat_views", cat)
    c.add("cat_hours", since)
    c.add("cat_share", values(df, "user_logcat_view_share_7d"))
    c.add("cat_price", np.log1p(budget))
    c.add("cat_views_best", cat - c.maximum(cat))
    c.add("cat_views_count", df.select(
        pl.len().over("search_id", "user_logcat_views_7d")).to_series().to_numpy())
    c.add("has_budget", valid)
    c.add("budget_diff", diff)
    # Отсутствие цены не должно выглядеть идеальным попаданием в бюджет.
    distance = np.where(valid, np.abs(diff), c.maximum(np.abs(diff)) + 1)
    c.relative("budget_dist", distance)
    c.add("budget_min", c.minimum(distance))
    c.add("budget_best", distance - c.minimum(distance))


def match(df, c, vectors, bge):
    """Релевантность и цена относительно аналогов. Само объявление исключено."""
    g = c.g
    queries = vectors[:g.n].astype(np.float32)
    titles = vectors[g.n:].astype(np.float32)
    cosine = np.einsum("ij,ij->i", queries[g.row], titles)
    c.relative("e5", cosine)
    c.relative("bge", bge, details=True)
    feats = c.data
    rel = np.mean([feats[k + "_z"] for k in ("idf_total", "e5", "bge")], axis=0)
    c.add("relevance", rel)
    c.add("p_corr_rel", c.mean(feats["pctr_z"] * rel))
    price = feats["price"]
    ctr = feats["pctr_z"]
    budget = feats["budget_dist"]
    out = np.zeros((len(df), 11), dtype=np.float32)
    for start, n in zip(g.start.tolist(), g.size.tolist()):
        if n == 1:
            continue
        s = slice(start, start + n)
        emb = titles[s]
        similarity = emb @ emb.T
        p = price[s]
        density = np.exp(-3 * np.abs(p[:, None] - p[None, :]))
        np.fill_diagonal(density, 0)
        np.fill_diagonal(similarity, 0)
        avg = similarity.sum(1) / (n - 1)
        weights = similarity - avg[:, None]
        np.fill_diagonal(weights, 0)
        scale = np.sqrt((weights**2).sum(1, keepdims=True) / (n - 1))
        weights /= np.maximum(scale, 1e-6)
        relevance = np.tile(rel[s], (n, 1))
        np.fill_diagonal(relevance, -np.inf)
        np.fill_diagonal(weights, -np.inf)
        sim = softmax(weights, axis=1)
        best = softmax(relevance, axis=1)
        out[s, :5] = np.column_stack((
            avg, similarity.max(1), rel[s] - sim @ rel[s], ctr[s] - sim @ ctr[s],
            (np.sign(p[:, None] - p) * sim).sum(1)
        ))
        out[s, 5:8] = np.column_stack((
            ctr[s] - best @ ctr[s], budget[s] - best @ budget[s], density @ rel[s] / n
        ))
        for j, w in enumerate((sim, best), 8):
            w[:, p == 0] = 0
            out[s, j] = p - (w @ p) / np.maximum(w.sum(1), 1e-6)
        out[s, 10] = density.sum(1) / (n - 1)
    names = ("center", "nearest", "match_advantage", "similar_click", "similar_price_rank",
             "click_advantage", "budget_advantage", "price_relevance",
             "similar_price", "relevant_price", "price_density")
    for name, x in zip(names, out.T):
        if name in ("center", "price_density"):
            c.relative(name, x)
        else:
            c.add(name, x)
    for k in ("similar_price", "relevant_price"):
        c.add(k + "_abs", np.abs(feats[k]))


def current_features(df, vectors, bge):
    c = Features(layout(df))
    numeric(df, c)
    history(df, c)
    lexical_features(df, c)
    match(df, c, vectors, bge)
    return c.frame()


def build_current(cache, files):
    for day, path in files.items():
        dest = cache / f"current_{day}.parquet"
        if dest.exists():
            continue
        df = subset(pl.read_parquet(path)).drop("target", strict=False)
        vec = np.load(cache / f"e5_{day}.npy")
        bge = np.load(cache / f"bge_{day}.npy")
        x = current_features(df, vec, bge)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError(f"Ошибка расчёта признаков за день {day}")
        x.write_parquet(dest)
        print(f"День {day} | {x.shape[1]} признаков на выдачу", flush=True)
        del x, vec, bge, df
