"""Tokens and loss labels of one training chat, using the model's own chat template.

The template is the one vLLM applies when it serves the model, so the model is trained on the text it is later
prompted with. A reply's tokens are found from where the template puts it: everything after the chat before it
(with the start of an assistant turn added) up to the end of the chat that ends with it, including the template's
end-of-turn marker, so the model also learns to stop. Labels are -100 (no loss) on every other token.
"""

IGNORE = -100


def reply_spans(tokenizer, messages: list[dict], train: list[bool]) -> tuple[str, list[tuple[int, int]]]:
    """The chat as text, and the character spans of the replies marked for training.

    Raises:
        SystemExit: If the template does not render a chat as the start of the chat one message longer, so that a
            reply cannot be located in the full text.
    """
    full = tokenizer.apply_chat_template(messages, tokenize=False)
    spans = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant" or not train[i]:
            continue
        before = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False)
        if not (upto.startswith(before) and full.startswith(upto)):
            raise SystemExit("the chat template does not render a shorter chat as the start of a longer one")
        spans.append((len(before), len(upto)))
    return full, spans


def tokenize(tokenizer, messages: list[dict], train: list[bool]) -> dict:
    """input_ids and labels of a chat; a token is learned when it starts inside a reply marked for training."""
    text, spans = reply_spans(tokenizer, messages, train)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(encoded["input_ids"])
    labels = [
        token if any(start <= offset[0] < end for start, end in spans) else IGNORE
        for token, offset in zip(ids, encoded["offset_mapping"], strict=True)
    ]
    return {"input_ids": ids, "labels": labels}
