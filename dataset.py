import base64
import gc
import hashlib
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import requests


DISK = "https://disk.yandex.ru/d/j5Z5loitHyjUjg"
CHECKSUMS = {
    "train.csv.gz": "fa744dbefb700509a3905f1f2f768541f71368846681ffa4083a590fe2b467d8",
    "test.csv.gz": "77a09b9b08742985b896bce4761c7845cccf97dcf5a61f43bca470c36cefde48",
    "sample_submission.csv": "37291996208cacd7c8b7f8f09b74b565c734730b31c10931d0a616ca73adda38",
    "pack_submission.py": "ef7430f95e26cf49bfa2b3e3346b410b113682aaa3e2cd35d7c0bc249db5b927",
}


def download(data: Path):
    data.mkdir(parents=True, exist_ok=True)
    api = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
    for name, expected in CHECKSUMS.items():
        dest = data / name
        if dest.exists():
            continue
        print("Скачиваю", name, flush=True)
        r = requests.get(api, params={"public_key": DISK, "path": "/" + name}, timeout=60)
        r.raise_for_status()
        temp = dest.with_name(name + ".part")
        digest = hashlib.sha256()
        with requests.get(r.json()["href"], stream=True, timeout=180) as src, temp.open("wb") as out:
            src.raise_for_status()
            for chunk in src.iter_content(1024 * 1024):
                out.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Файл {name} изменился. Проверьте источник {DISK}")
        temp.replace(dest)


DISCOUNT = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))


class Lists:
    """Границы выдач. Для коротких списков удобно сортировать матрицу с дополнением."""

    def __init__(self, sizes):
        self.size = np.ascontiguousarray(sizes, dtype=np.int32)
        if self.size.ndim != 1 or not self.size.size or self.size.min() < 1:
            raise ValueError("Ожидались непустые группы.")
        self.n = len(self.size)
        self.start = np.r_[0, self.size.cumsum()[:-1]]
        self.row = np.repeat(np.arange(self.n, dtype=np.int32), self.size)
        self.col = np.arange(len(self.row), dtype=np.int32) - self.start[self.row]
        self.shape = self.n, int(self.size.max())

    def matrix(self, x, fill=0):
        m = np.full(self.shape, fill, dtype=x.dtype)
        m[self.row, self.col] = x
        return m

    def total(self, x):
        return np.add.reduceat(x, self.start)

    def dcg(self, target, score):
        # При равных оценках порядок определяется по item_id.
        score = np.asarray(score, dtype=np.float64)
        if score.shape != self.row.shape or not np.isfinite(score).all():
            raise ValueError("Нужен один конечный прогноз на каждую строку.")
        neg = self.matrix(-score, np.inf)
        idx = neg.argsort(axis=1, kind="stable")[:, :10]
        top = np.take_along_axis(self.matrix(np.asarray(target)), idx, axis=1)
        return (top * DISCOUNT[:top.shape[1]]).sum(axis=1)

    def ideal(self, target):
        return self.dcg(target, target)

    def ndcg(self, target, score):
        denom = self.ideal(target)
        active = denom > 0
        if not active.any():
            raise ValueError("Нет выдач с действиями.")
        return self.dcg(target, score)[active] / denom[active]


KEYS = ["search_id", "item_id"]
STRING = ["search_id", "item_id", "query", "title"]
INT = ["day", "category", "location_id", "user_known", "user_history_present",
       "user_views_7d", "user_item_views_7d", "user_logcat_views_7d"]
FLOAT = ["price", "pctr", "item_age_days", "user_item_hours_since_view",
         "user_logcat_view_share_7d", "user_logcat_hours_since_view",
         "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d"]


def read_days(data: Path, cache: Path, part: str):
    cache.mkdir(parents=True, exist_ok=True)
    spec = {**dict.fromkeys(STRING, pl.String), **dict.fromkeys(INT, pl.Int32),
            **dict.fromkeys(FLOAT, pl.Float64)}
    if part == "train":
        spec["target"] = pl.Int8
    frame = pl.read_csv(data / f"{part}.csv.gz", schema_overrides=spec)
    if set(frame.columns) != set(spec) or not frame.height:
        raise ValueError(f"{part}: проверьте набор данных")
    if part == "train" and (frame["target"].null_count() or not frame["target"].is_in([0, 1, 3]).all()):
        raise ValueError("Недопустимая метка")
    days = sorted(frame["day"].unique().to_list())
    if frame.select(pl.struct(["search_id", "day"]).n_unique()).item() != frame["search_id"].n_unique():
        raise ValueError("Одна выдача встретилась в нескольких днях")
    for day in days:
        block = frame.filter(pl.col("day") == day).sort(KEYS)
        if any(block[k].null_count() or block[k].eq("").any() for k in KEYS):
            raise ValueError("Пустой ключ")
        if block.select(pl.struct(KEYS).n_unique()).item() != len(block):
            raise ValueError("Дублирование пары")
        block.write_parquet(cache / f"{part}_{day}.parquet")
    print(f"{part} | {frame.height:,} строк, {frame['search_id'].n_unique():,} выдач, дни {days}",
          flush=True)
    return days


def prepare(data: Path, cache: Path):
    train = read_days(data, cache, "train")
    gc.collect()
    test = read_days(data, cache, "test")
    if max(train) >= min(test):
        raise ValueError("Ожидался хронологический тестовый период")
    return train, test


def cache_dir(data: Path, root: Path) -> Path:
    # При замене исходных файлов старые векторы не должны попасть в другой набор.
    h = hashlib.sha256()
    for name in ("train.csv.gz", "test.csv.gz"):
        with (data / name).open("rb") as src:
            while block := src.read(1024 * 1024):
                h.update(block)
    return root / h.hexdigest()[:16]


def subset(frame: pl.DataFrame) -> pl.DataFrame:
    if "target" in frame.columns:
        frame = frame.filter(pl.col("target").max().over("search_id") > 0)
    return frame


def layout(frame):
    sizes = frame["search_id"].rle().struct.field("len").to_numpy()
    return Lists(sizes)


def verify(data: Path, folder: Path):
    keys = ["search_id", "item_id"]
    types = dict.fromkeys(keys, pl.String)
    ref = pl.read_csv(data / "sample_submission.csv", columns=keys, schema_overrides=types)
    df = pl.read_csv(folder / "submission.csv", schema_overrides={**types, "score": pl.Float64})
    if df.columns != keys + ["score"] or not df.select(keys).equals(ref):
        raise ValueError("CSV не совпадает с шаблоном")
    if df["score"].null_count() or not df["score"].is_finite().all():
        raise ValueError("Пропущенные или бесконечные оценки")
    ordered = df.sort(keys)
    header, test_id, encoded = (folder / "submission-top10.txt").read_text("ascii").splitlines()
    digest = hashlib.sha256()
    for q, i in ordered.select(keys).iter_rows():
        digest.update(f"{len(q)}:{q}{len(i)}:{i}".encode())
    if header != "BOOTCAMP-TOP10-1" or digest.hexdigest() != test_id:
        raise ValueError("Не совпадает идентификатор теста")
    pos = pl.int_range(pl.len()).over("search_id")
    top = (ordered.with_columns(position=pos)
           .sort(["search_id", "score", "item_id"], descending=[False, True, False])
           .filter(pos < 10))
    n = ordered.group_by("search_id").len()["len"].max()
    dtype = "u1" if n <= 256 else "<u2" if n <= 65536 else "<u4"
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    if not np.array_equal(np.frombuffer(raw, dtype), top["position"].to_numpy()):
        raise ValueError("Текст не совпадает с топ-10 из CSV")
    print(f"Проверено {len(df):,} пар, {df['search_id'].n_unique():,} выдач, {len(top):,} позиций")


def pack(data, folder):
    txt = folder / "submission-top10.txt"
    tmp = folder / "submission-top10.new.txt"
    subprocess.run([sys.executable, str(data / "pack_submission.py"), str(folder / "submission.csv"),
                    "--candidates", str(data / "test.csv.gz"), "--output", str(tmp)], check=True)
    tmp.replace(txt)
    verify(data, folder)
