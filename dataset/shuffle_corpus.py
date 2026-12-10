"""Shuffle all framed records across all 6 domains in bitllm_corpus.bin so Train (95%) and Val (5%) match."""
import random
import re
from collections import Counter
from pathlib import Path

CORPUS_PATH = Path(r"C:\Leisure\BinaryLLM\dataset\bitllm_corpus.bin")
data = CORPUS_PATH.read_bytes()

# Every record boundary is 0xFF immediately followed by a domain header (0xA1..0xA6) + '<'
pattern = re.compile(rb"(?<=\xff)(?=[\xa1-\xa6]<)")
records = pattern.split(data)

assert sum(len(r) for r in records) == len(data), "Byte count mismatch!"
print(f"Split into {len(records):,} records ({len(data)/1e6:.2f} MB), 0 bytes lost.")

rng = random.Random(42)
rng.shuffle(records)

shuffled = b"".join(records)
CORPUS_PATH.write_bytes(shuffled)

# Verify Train (95%) vs Val (5%) domain distribution
split_idx = int(len(records) * 0.95)
train_counts = Counter(f"0x{r[0]:02X}" for r in records[:split_idx])
val_counts = Counter(f"0x{r[0]:02X}" for r in records[split_idx:])
print("Train 95% record counts:", dict(sorted(train_counts.items())))
print("Val    5% record counts:", dict(sorted(val_counts.items())))
