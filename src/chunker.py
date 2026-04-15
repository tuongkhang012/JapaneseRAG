from typing import List, Dict


def split_into_blocks(text: str) -> List[str]:
    return [block.strip() for block in text.split("\n\n") if block.strip()]


def split_large_blocks(block: str, max_size: int = 900) -> List[str]:
    # If the block is not big
    if len(block) <= max_size:
        return [block]

    # Line-based split:
    lines = [line.strip() for line in block.split("\n") if line.strip()]
    if len(lines) > 1:
        pieces = []
        current = ""

        # Stitching line until it reaches the max_size
        for line in lines:
            temp = line if not current else current + "\n" + line
            if len(temp) <= max_size:
                current = temp
            else:
                if current:
                    pieces.append(current)
                current = line

        if current:
            pieces.append(current)

        if all(len(p) <= max_size for p in pieces):
            return pieces

    # Fixed-size preferrably newline split:
    pieces = []
    remaining = block
    while len(remaining) > max_size:
        cut = remaining.rfind("\n", 0, max_size)
        if cut == -1 or cut < max_size // 2:
            cut = max_size

        piece = remaining[:cut].strip()
        if piece:
            pieces.append(piece)

        remaining = remaining[cut:].strip()

    if remaining:
        pieces.append(remaining)

    return pieces


def merge_short_blocks(blocks: List[str], short_threshold: int = 80) -> List[str]:
    """
    Merge short blocks (usually titles) to their neighboring blocks.
    :param blocks: List of blocks
    :param short_threshold: Threshold to consider if the block is too short
    """
    if not blocks:
        return blocks

    merged = []
    i = 0

    while i < len(blocks):
        block = blocks[i]

        if len(block) <= short_threshold:
            # Attach short blocks to the next block
            if i + 1 < len(blocks):
                merged.append(block + "\n\n" + blocks[i + 1])
                i += 2
                continue
            # Attach short blocks to the previous block if there's no more block
            elif merged:
                merged[-1] = merged[-1] + "\n\n" + block
                i += 1
                continue

        merged.append(block)
        i += 1

    return merged


def merge_blocks_into_chunks(blocks: List[str],
                             target_size: int = 700, max_size: int = 900) -> List[str]:
    if not blocks:
        return []

    chunks = []
    current_blocks = []
    current_len = 0

    for block in blocks:
        block_len = len(block)

        if not current_blocks:
            current_blocks = [block]
            current_len = block_len
            continue

        candidate_len = current_len + 2 + block_len # 2 for "\n\n"

        if candidate_len > max_size:
            chunks.append("\n\n".join(current_blocks))
            current_blocks = [block]
            current_len = block_len
            continue

        current_blocks.append(block)
        current_len = candidate_len

        if current_len >= target_size:
            chunks.append("\n\n".join(current_blocks))
            current_blocks = []
            current_len = 0

    if current_blocks:
        chunks.append("\n\n".join(current_blocks))

    return chunks


def chunk_page(page: Dict, target_size: int = 700, max_size: int = 900,
               short_threshold: int = 80) -> List[Dict]:
    page_number = page["page_number"]
    source = page["source"]
    text = page["normalized_text"]

    raw_blocks = split_into_blocks(text)

    oversized_blocks = []
    for block in raw_blocks:
        oversized_blocks.extend(split_large_blocks(block, max_size=max_size))

    merged_blocks = merge_short_blocks(oversized_blocks, short_threshold=short_threshold)

    final_text_chunks = merge_blocks_into_chunks(merged_blocks,
                                                 target_size=target_size, max_size=max_size)

    chunk_records = []
    for i, chunk_text in enumerate(final_text_chunks, start=1):
        chunk_records.append({
            "chunk_id": f"p{page_number:04d}_c{i:03d}",
            "page_number": page_number,
            "source": source,
            "text": chunk_text,
            "char_count": len(chunk_text),
        })

    return chunk_records