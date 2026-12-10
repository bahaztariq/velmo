"""Search Hugging Face and Kaggle for datasets and models.

Everything here works without credentials for public content. Hugging Face's
search API is open. Kaggle's search API wants an API key, so without one we
show a curated list of popular public Kaggle entries (which download fine
anonymously) and say so in the response.
"""

from dataclasses import asdict, dataclass

import httpx

from kerniq_api.config import get_settings

HF = "https://huggingface.co"
HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
KAGGLE = "https://www.kaggle.com/api/v1"
TIMEOUT = httpx.Timeout(15.0, connect=5.0)


@dataclass
class HubItem:
    source: str  # huggingface | kaggle
    id: str  # repo id or Kaggle handle
    title: str
    url: str
    downloads: int | None = None
    likes: int | None = None
    task: str | None = None
    size_bytes: int | None = None
    gated: bool = False
    curated: bool = False


# Popular public Kaggle entries, shown when no Kaggle key is configured.
KAGGLE_DATASETS = [
    ("uciml/iris", "Iris Species"),
    ("blastchar/telco-customer-churn", "Telco Customer Churn"),
    ("mlg-ulb/creditcardfraud", "Credit Card Fraud Detection"),
    ("camnugent/california-housing-prices", "California Housing Prices"),
    ("uciml/breast-cancer-wisconsin-data", "Breast Cancer Wisconsin (Diagnostic)"),
    ("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews", "IMDB 50K Movie Reviews"),
    ("zalando-research/fashionmnist", "Fashion MNIST"),
    ("tongpython/cat-and-dog", "Cat and Dog images"),
]
KAGGLE_MODELS = [
    ("google/gemma-3", "Gemma 3", "text-generation"),
    ("google/gemma-2", "Gemma 2", "text-generation"),
    ("google/paligemma-2", "PaliGemma 2", "image-text-to-text"),
    ("metaresearch/llama-3.2", "Llama 3.2", "text-generation"),
]


def _hf_headers() -> dict:
    token = get_settings().hf_token
    return {"Authorization": f"Bearer {token}"} if token else {}


def _kaggle_auth() -> tuple[str, str] | None:
    s = get_settings()
    return (s.kaggle_username, s.kaggle_key) if s.kaggle_username and s.kaggle_key else None


def _matches(q: str, *fields: str) -> bool:
    q = q.lower().strip()
    return not q or any(q in f.lower() for f in fields)


# ------------------------------------------------------------------ Hugging Face

async def hf_search(kind: str, q: str, limit: int, client: httpx.AsyncClient) -> list[HubItem]:
    """kind is 'datasets' or 'models'."""
    params = {"search": q, "limit": limit, "sort": "downloads", "direction": -1}
    r = await client.get(f"{HF}/api/{kind}", params=params, headers=_hf_headers())
    r.raise_for_status()
    items = []
    for d in r.json():
        rid = d.get("id") or d.get("modelId")
        if not rid or d.get("private"):
            continue
        items.append(HubItem(
            source="huggingface", id=rid, title=rid,
            url=f"{HF}/{'datasets/' if kind == 'datasets' else ''}{rid}",
            downloads=d.get("downloads"), likes=d.get("likes"),
            task=d.get("pipeline_tag") or next(
                (t.split(":", 1)[1] for t in d.get("tags", []) if t.startswith("task_categories:")), None),
            gated=bool(d.get("gated"))))
    return items


async def hf_splits(dataset_id: str, client: httpx.AsyncClient) -> list[dict]:
    r = await client.get(f"{HF_DATASETS_SERVER}/splits", params={"dataset": dataset_id},
                         headers=_hf_headers())
    if r.status_code in (401, 403):
        raise PermissionError("This dataset is gated or private. Set KERNIQ_HF_TOKEN to access it.")
    r.raise_for_status()
    return [{"config": s["config"], "split": s["split"]} for s in r.json().get("splits", [])]


async def hf_parquet_urls(dataset_id: str, config: str, split: str,
                          client: httpx.AsyncClient) -> list[str]:
    r = await client.get(f"{HF}/api/datasets/{dataset_id}/parquet/{config}/{split}",
                         headers=_hf_headers())
    if r.status_code in (401, 403):
        raise PermissionError("This dataset is gated or private. Set KERNIQ_HF_TOKEN to access it.")
    r.raise_for_status()
    return list(r.json())


# ------------------------------------------------------------------ Kaggle

def _kaggle_curated(kind: str, q: str) -> list[HubItem]:
    if kind == "datasets":
        return [HubItem("kaggle", h, t, f"https://www.kaggle.com/datasets/{h}", curated=True)
                for h, t in KAGGLE_DATASETS if _matches(q, h, t)]
    return [HubItem("kaggle", h, t, f"https://www.kaggle.com/models/{h}", task=task, curated=True,
                    gated=h.startswith("metaresearch/"))
            for h, t, task in KAGGLE_MODELS if _matches(q, h, t)]


async def kaggle_search(kind: str, q: str, limit: int,
                        client: httpx.AsyncClient) -> tuple[list[HubItem], str]:
    """Returns (items, status). status: ok | curated (no key) | error."""
    auth = _kaggle_auth()
    if auth is None:
        return _kaggle_curated(kind, q)[:limit], "curated"
    try:
        r = await client.get(f"{KAGGLE}/{kind}/list", params={"search": q, "page": 1}, auth=auth)
        r.raise_for_status()
        data = r.json()
    except (httpx.HTTPError, ValueError):
        return _kaggle_curated(kind, q)[:limit], "error"
    rows = data.get(kind, data) if isinstance(data, dict) else data
    items = []
    for d in rows[:limit]:
        if kind == "datasets":
            ref = d.get("ref", "")
            items.append(HubItem("kaggle", ref, d.get("title") or ref,
                                 f"https://www.kaggle.com/datasets/{ref}",
                                 downloads=d.get("downloadCount"), likes=d.get("voteCount"),
                                 size_bytes=d.get("totalBytes")))
        else:
            ref = d.get("ref") or f"{d.get('owner', '')}/{d.get('slug', '')}"
            items.append(HubItem("kaggle", ref, d.get("title") or ref,
                                 f"https://www.kaggle.com/models/{ref}", likes=d.get("voteCount")))
    return items, "ok"


# ------------------------------------------------------------------ combined

async def search(kind: str, q: str, source: str, limit: int) -> dict:
    out: dict = {"results": [], "huggingface": "skipped", "kaggle": "skipped"}
    async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True) as client:
        if source in ("all", "huggingface"):
            try:
                out["results"] += [asdict(i) for i in await hf_search(kind, q, limit, client)]
                out["huggingface"] = "ok"
            except httpx.HTTPError:
                out["huggingface"] = "error"
        if source in ("all", "kaggle"):
            items, status = await kaggle_search(kind, q, limit, client)
            out["results"] += [asdict(i) for i in items]
            out["kaggle"] = status
    if out["kaggle"] == "curated":
        out["kaggle_note"] = ("Showing popular Kaggle picks. Any public Kaggle dataset can also be "
                              "imported by pasting its link. Add a Kaggle API key for full search.")
    return out
