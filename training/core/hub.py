"""Hub commits shared by the EN-VI dataset's publisher (`en_vi_dataset.publish`) and the cache
publisher (`cache.publish`): their size and their retries; the column reads of a dataset's
parquet files without their audio (`read_columns`); and a whole file's bytes in one stream
(`read_file`)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TYPE_CHECKING, TypeVar

from training.core.paths import log

if TYPE_CHECKING:
    import pyarrow as pa

RETRIES = 5  # a failed commit is retried after 1, 2, 4, 8 and 16 minutes, then stops the run
RETRY_WAIT = 60
# 2-7 min of upload, all a stop loses; ~20-30 commits an hour, under the Hub's commit quota (~100
# an hour). Seeding a repository with bytes Xet already holds ran at ~110 an hour, none refused.
COMMIT_BYTES = 4_000_000_000
T = TypeVar("T")


def retried(what: str, fn: Callable[[], T]) -> T:
    for attempt in range(RETRIES + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == RETRIES:
                raise
            wait = RETRY_WAIT * 2**attempt
            log(f"{what} failed ({type(e).__name__}: {e}); retrying in {wait // 60} min")
            time.sleep(wait)


def read_columns(repo_id: str, path: str, columns: list[str], revision: str | None = None,
                 token: str | None = None) -> pa.Table:
    """`columns` of a dataset's parquet file on the Hub, without the rest: pyarrow reads their column
    chunks as byte ranges straight from the file's CDN location (20 requests, 231 KB of a 205 MB
    Common Voice shard of the EN-VI dataset, 1.8 s). Through the Hub's resolve URL
    (`HfFileSystem`) every range waits on a redirect (~5x slower), and fsspec's own planner
    (`fsspec.parquet`) merged that shard into one range of the whole file. Retried as a commit
    is (`retried`)."""
    import pyarrow.parquet as pq
    from fsspec.implementations.http import HTTPFileSystem
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    def read() -> pa.Table:
        url = hf_hub_url(repo_id, path, repo_type="dataset", revision=revision)
        location = get_hf_file_metadata(url, token=token).location
        with HTTPFileSystem().open(location, "rb", cache_type="none") as handle:
            return pq.ParquetFile(handle, pre_buffer=True).read(columns=columns)

    return retried(f"reading {repo_id}/{path}", read)


def read_file(repo_id: str, path: str, revision: str | None = None, token: str | None = None) -> bytes:
    """A dataset file's bytes, downloaded whole by curl in one stream from its CDN location, which drops
    a connection crawling under 1 MB/s for 30 s and resumes on a new one (some Hub connections crawl
    and never time out: real-vi-tranche.md). For a file read for its audio (nearly all of its bytes),
    this beats `read_columns`: a 232 MB EN-VI shard came in 7.5 s (31 MB/s, the Mac's line) against
    20.4 s by column ranges. Parallel ranges were slower (8: 23 MB/s). Retried as a commit is."""
    import subprocess
    import tempfile

    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    def read() -> bytes:
        meta = get_hf_file_metadata(hf_hub_url(repo_id, path, repo_type="dataset", revision=revision), token=token)
        with tempfile.NamedTemporaryFile(prefix="hub-read-", suffix=".part") as part:  # a killed read leaves it
            for _ in range(20):
                done = subprocess.run(["curl", "-sSfL", "--speed-limit", "1000000", "--speed-time", "30", "-C", "-",
                                       "-o", part.name, meta.location]).returncode == 0
                if done:
                    break
            else:
                raise RuntimeError(f"{repo_id}/{path}: 20 download attempts failed")
            data = open(part.name, "rb").read()
        if meta.size is not None and len(data) != meta.size:
            raise RuntimeError(f"{repo_id}/{path}: {len(data)} bytes downloaded, the Hub lists {meta.size}")
        return data

    return retried(f"downloading {repo_id}/{path}", read)
