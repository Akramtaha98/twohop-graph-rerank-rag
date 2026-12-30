"""Times the per-query line in EntityGraph.bridges(): inv = {j: e for e, j in vocab.items()} (synthetic vocabulary of the reported size)."""
import time, sys
for m in map(int, sys.argv[1:]):
    vocab = {f"entity number {i}": i for i in range(m)}
    t = time.perf_counter()
    for _ in range(5):
        inv = {j: e for e, j in vocab.items()}
    print(f"{m} entities: {1000*(time.perf_counter()-t)/5:.0f} ms per query")
