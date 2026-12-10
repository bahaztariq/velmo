import pytest

from kerniq_api.ftformat import FormatError, convert, detect, memory_estimate_gb


def test_detects_formats():
    assert detect(["messages"]) == "chat"
    assert detect(["conversations", "id"]) == "chat"
    assert detect(["instruction", "input", "output"]) == "alpaca"
    assert detect(["question", "answer"]) == "prompt_completion"
    assert detect(["text"]) == "text"
    assert detect(["prompt", "chosen", "rejected"]) == "preference"
    with pytest.raises(FormatError):
        detect(["a", "b"])


def test_sharegpt_and_system_prompt():
    fmt, recs, skipped = convert([{"conversations": [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]}], system="Be brief.")
    assert fmt == "chat" and skipped == 0
    assert recs[0]["messages"] == [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"},
                                   {"role": "assistant", "content": "hello"}]


def test_alpaca_becomes_prompt_completion_and_skips_blanks():
    rows = [{"instruction": "Add", "input": "2 and 3", "output": "5"}, {"instruction": "Say hi", "input": "", "output": ""}]
    fmt, recs, skipped = convert(rows)
    assert fmt == "alpaca" and skipped == 1
    assert recs[0] == {"prompt": [{"role": "user", "content": "Add\n\n2 and 3"}], "completion": [{"role": "assistant", "content": "5"}]}


def test_column_override_and_preference():
    _, recs, _ = convert([{"q": "x", "a": "y"}], "prompt_completion", {"prompt": "q", "completion": "a"})
    assert recs[0]["completion"][0]["content"] == "y"
    _, recs, _ = convert([{"prompt": "p", "chosen": "good", "rejected": "bad"}], method="dpo")
    assert recs[0]["chosen"] == [{"role": "assistant", "content": "good"}]
    with pytest.raises(FormatError, match="DPO"):
        convert([{"text": "t"}], method="dpo")
    with pytest.raises(FormatError, match="for DPO"):
        convert([{"prompt": "p", "chosen": "a", "rejected": "b"}], method="sft")


def test_memory_estimate_orders_techniques():
    full, lora, qlora = (memory_estimate_gb(7, t) for t in ("full", "lora", "qlora"))
    assert full > lora > qlora
    assert 4 < qlora < 8 and 14 < lora < 20
