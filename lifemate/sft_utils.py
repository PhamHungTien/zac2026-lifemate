"""Pure data/step guards shared by the SFT runner and CPU tests."""


def encode_segments(example, tokenizer, max_length):
    if max_length < 2:
        raise ValueError('max_length must be at least 2')
    ids, labels = [], []
    for text, flag in example['segments']:
        if not isinstance(text, str) or flag not in (0, 1):
            raise ValueError('segments must contain string text and 0/1 loss flags')
        tokens = tokenizer.encode(text, add_special_tokens=False)
        ids.extend(tokens)
        labels.extend(tokens if flag else [-100] * len(tokens))
    if len(ids) > max_length:
        raise ValueError(f'sequence has {len(ids)} tokens, exceeds max_len={max_length}; refusing silent truncation')
    if len(ids) < 2 or not any(y != -100 for y in labels[1:]):
        raise ValueError('sequence has no shifted supervised tokens')
    return ids, labels


def accumulation_group_size(batch_index, total_batches, accumulation):
    if accumulation < 1 or not 0 <= batch_index < total_batches:
        raise ValueError('invalid accumulation group')
    start = batch_index // accumulation * accumulation
    return min(accumulation, total_batches - start)
