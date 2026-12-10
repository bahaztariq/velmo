import json
import os
import uuid
from pathlib import Path

import pytest

_tmp = Path(os.environ.setdefault("KERNIQ_TEST_TMP", "/tmp/kerniq-finetune-tests"))
_tmp.mkdir(parents=True, exist_ok=True)
os.environ["KERNIQ_DATABASE_URL"] = os.environ.get("KERNIQ_TEST_DATABASE_URL", f"sqlite+aiosqlite:///{_tmp}/test.db")
os.environ["KERNIQ_DATA_DIR"] = str(_tmp / "home")
os.environ["KERNIQ_REDIS_URL"] = "redis://127.0.0.1:1/0"  # nothing listens: events are skipped
os.environ.setdefault("KERNIQ_SECRET_KEY", "test")

QA = [("What is the capital of France?", "Paris."), ("What is two plus two?", "Four."), ("What colour is the sky?", "Blue."),
      ("Name a fruit.", "Apple."), ("What do bees make?", "Honey."), ("What is ice made of?", "Water."),
      ("How many legs does a cat have?", "Four."), ("What is the opposite of hot?", "Cold.")] * 3


@pytest.fixture(scope="session")
def db():
    from kerniq_api.models import Base
    from kerniq_api.runtime import _maker

    engine = _maker().kw["bind"]
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture(scope="session")
def project(db):
    from kerniq_api.models import Project, ProjectCategory, User, Workspace
    from kerniq_api.runtime import session

    with session() as s:
        u = User(email="t@example.com", name="T", password_hash="x")
        s.add(u)
        s.flush()
        w = Workspace(name="W", created_by=u.id)
        s.add(w)
        s.flush()
        p = Project(workspace_id=w.id, name="P", category=ProjectCategory.llm_finetuning, created_by=u.id)
        s.add(p)
        s.commit()
        return {"user": u.id, "project": p.id}


def make_dataset(project, rows: list[dict], name="data"):
    from kerniq_api.models import Dataset, DatasetFormat, DatasetVersion
    from kerniq_api.runtime import session

    path = _tmp / f"{name}-{uuid.uuid4().hex[:6]}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with session() as s:
        d = Dataset(project_id=project["project"], name=name, format=DatasetFormat.jsonl, created_by=project["user"])
        s.add(d)
        s.flush()
        s.add(DatasetVersion(dataset_id=d.id, version=1, original_filename=path.name, storage_path=str(path),
                             size_bytes=path.stat().st_size, sha256="0" * 64, created_by=project["user"]))
        s.commit()
        return d.id


def make_experiment(project, dataset_id, **config):
    from kerniq_api.models import Experiment, Framework
    from kerniq_api.runtime import session

    with session() as s:
        e = Experiment(project_id=project["project"], name="ft run", framework=Framework.finetune, task="text_generation",
                       algorithm=config.get("method", "sft"), dataset_id=dataset_id, dataset_version=1,
                       config={"task": "text_generation", **config}, created_by=project["user"])
        s.add(e)
        s.commit()
        return str(e.id)


def load_experiment(exp_id):
    from kerniq_api.models import Experiment
    from kerniq_api.runtime import session

    with session() as s:
        return s.get(Experiment, uuid.UUID(exp_id))


@pytest.fixture(scope="session")
def tiny_model() -> Path:
    """A tiny Llama with random weights and a tokenizer trained here, so tests need no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from kerniq_finetune.models import CHATML

    path = _tmp / "tiny-llama"
    if (path / "config.json").exists():
        return path
    specials = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<pad>"]
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    corpus = [f"{q} {a} user assistant system" for q, a in QA] * 20
    tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    from tokenizers import decoders

    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="<|im_end|>", pad_token="<pad>")
    fast.chat_template = CHATML
    fast.save_pretrained(path)
    cfg = LlamaConfig(vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id,
                      pad_token_id=fast.pad_token_id, tie_word_embeddings=False)
    import torch

    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(path, safe_serialization=True)
    return path
