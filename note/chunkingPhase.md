# Observation
- Splitted into blocks first, some block are just the title (Page 1, Page 3)
- Chunk size initials are based on this website:
  - https://medium.com/@averyaveavi/a-guide-to-setting-embedding-chunk-length-finding-the-sweet-spot-between-small-and-large-chunks-03093464ee8a
  - https://tonybaloney.github.io/posts/cjk-chinese-japanese-korean-llm-ai-best-practices.html
# Strategy
- Oversized blocks were split further when needed.
- Very short blocks (usually title blocks) such as headings were merged with neighboring blocks to avoid weak standalone chunks.
- Final chunks were created with a target size of about 700 characters and a maximum size of 900 characters.
- Each chunk stores `chunk_id`, `page_number`, `source`, and `char_count`.