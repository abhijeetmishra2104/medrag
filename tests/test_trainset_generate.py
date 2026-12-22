import json

from medrag.trainset.generate import EXAMPLE_REPLY, STYLES, build_messages, parse_reply


def test_parse_reply_reads_the_json_object_even_with_extra_text():
    reply = 'Sure!\n{"keyword": "a  b", "question": "c?", "clinical": "d?"}\nDone.'
    assert parse_reply(reply) == {"keyword": "a b", "question": "c?", "clinical": "d?"}


def test_parse_reply_rejects_missing_or_empty_styles():
    assert parse_reply('{"keyword": "a", "question": "b"}') is None
    assert parse_reply('{"keyword": "a", "question": "", "clinical": "c"}') is None
    assert parse_reply("no json here") is None


def test_the_worked_example_has_all_styles_and_the_passage_comes_last():
    assert set(json.loads(EXAMPLE_REPLY)) == set(STYLES)
    msgs = build_messages("Title", "Body text.")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1]["content"].endswith("Title\nBody text.")


def test_token_batches_respect_item_and_token_limits():
    from medrag.trainset.generate import token_batches

    lengths = [100, 100, 100, 400, 400, 900]
    batches = token_batches(list(range(6)), lengths, max_items=3, max_tokens=1000)
    assert batches == [[0, 1, 2], [3, 4], [5]]
    assert sum(len(b) for b in batches) == 6
