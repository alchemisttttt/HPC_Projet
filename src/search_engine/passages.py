def split_article(text, target_words=80, min_paragraph_words=8, max_words=150):
    """Cut one article into passages of about target_words words (never above max_words)."""
    passages = []
    buffer = []
    word_count = 0

    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        words = paragraph.split()
        n_words = len(words)

        if n_words < min_paragraph_words:          # headings and fragments
            continue
        if not paragraph.rstrip("\"')]”’").endswith((".", "!", "?")):
            continue                               # category lines, lists, headings

        # a huge paragraph is cut into pieces of target_words words
        if n_words > max_words:
            pieces = [" ".join(words[i:i + target_words])
                      for i in range(0, n_words, target_words)]
            # a tiny last piece is merged into the previous one
            if len(pieces) > 1 and len(pieces[-1].split()) < min_paragraph_words:
                tail = pieces.pop()
                pieces[-1] += " " + tail
        else:
            pieces = [paragraph]

        for piece in pieces:
            n = len(piece.split())
            if buffer and word_count + n > max_words:   # would be too long: close first
                passages.append(" ".join(buffer))
                buffer = []
                word_count = 0
            buffer.append(piece)
            word_count += n
            if word_count >= target_words:              # passage is full, close it
                passages.append(" ".join(buffer))
                buffer = []
                word_count = 0

    if buffer:                                     # leftover at the end of the article
        passages.append(" ".join(buffer))

    return passages