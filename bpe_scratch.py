import collections

def get_stats(ids):
    counts = collections.defaultdict(int)
    for pair in zip(ids, ids[1:]):
        counts[pair] += 1
    return counts

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        # If we find the pair at position i and i+1, replace with new token idx
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids

# 1. Input Text (Raw Bytes)
text = "hello hello world low lower newest"
tokens = list(text.encode("utf-8")) # [104, 101, 108, 108, 111, ...]

print(f"Original Length: {len(tokens)}")

# 2. Train BPE (Perform 3 Merges)
vocab_size = 256 # Start with standard ASCII bytes
num_merges = 3 

for i in range(num_merges):
    stats = get_stats(tokens)
    if not stats: break
    
    # Find most frequent pair
    best_pair = max(stats, key=stats.get)
    print(f"Merge {i+1}: {best_pair} -> {vocab_size}")
    
    # Replace in sequence
    tokens = merge(tokens, best_pair, vocab_size)
    vocab_size += 1

print(f"Compressed Length: {len(tokens)}")
# You just built a Tokenizer!