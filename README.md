# sketchkit

Probabilistic data structures and streaming sketches for Python.

`sketchkit` is a small, dependency-light toolkit for the family of "sketch"
algorithms used in analytics and observability pipelines: Bloom filters,
Count-Min Sketches, HyperLogLog, t-digest, MinHash + LSH, and a handful of
classical streaming algorithms (reservoir sampling, Space-Saving Top-K).

These structures trade a small, controllable amount of accuracy for
massive reductions in memory and CPU. They are the primitives behind
distinct-count queries, frequency estimation, percentile dashboards,
deduplication caches, near-duplicate detection, and many other
production workloads.

## Install

```sh
pip install sketchkit
```

The only runtime dependency is [`mmh3`](https://pypi.org/project/mmh3/)
for fast, well-distributed MurmurHash3 hashing.

## Quick tour

### Bloom filter — set membership

```python
from sketchkit import BloomFilter

bf = BloomFilter(capacity=100_000, error_rate=0.001)
bf.update(["alice", "bob", "carol"])

"alice" in bf      # True
"dave"  in bf      # False (with ~0.1% chance of false positive)
bf.expected_fpr()  # ~0.001 once the filter is loaded
```

### Count-Min Sketch — frequency estimation

```python
from sketchkit import CountMinSketch

cms = CountMinSketch(epsilon=1e-3, delta=1e-3)
for word in stream_of_tokens():
    cms.update(word)

cms.estimate("the")            # approximate count
cms.heavy_hitters(vocabulary,  # items above 1% of total stream
                  threshold=0.01)
```

### HyperLogLog — distinct count

```python
from sketchkit import HyperLogLog

hll = HyperLogLog(precision=14)   # ~16 KiB, ~0.8% std error
hll.update(user_ids)
print(len(hll))                   # estimated cardinality
```

### Reservoir sampling — uniform sample over a stream

```python
from sketchkit import ReservoirSampler

rs = ReservoirSampler(k=1000, seed=42)
for event in firehose():
    rs.offer(event)

sample = rs.sample  # 1000 uniformly-chosen events
```

### Space-Saving Top-K

```python
from sketchkit import TopK

top = TopK(k=20)
for word in stream_of_tokens():
    top.offer(word)

for item, count in top.top():
    print(item, count, "± at most", top.error(item))
```

### t-digest — streaming quantiles

```python
from sketchkit import TDigest

td = TDigest(delta=200)
for latency_ms in measurements:
    td.add(latency_ms)

td.quantile(0.50)   # median
td.quantile(0.99)   # p99
td.quantile(0.999)  # p999
```

### MinHash + LSH — near-duplicate detection

```python
from sketchkit import MinHash, MinHashLSH

def shingles(text, k=5):
    return {text[i:i+k] for i in range(len(text) - k + 1)}

a, b = MinHash(num_perm=128), MinHash(num_perm=128)
a.update(shingles(doc_a))
b.update(shingles(doc_b))
a.jaccard(b)   # ~ Jaccard(shingles(doc_a), shingles(doc_b))

index = MinHashLSH(threshold=0.7, num_perm=128)
index.insert("doc-a", a)
index.insert("doc-b", b)
index.query(MinHash(num_perm=128).update(shingles(query_doc)))
```

## Design notes

- **Hashing.** All structures share a single hashing layer built on top
  of MurmurHash3. Where multiple independent hashes are required (Bloom
  filters, Count-Min Sketch) we use the Kirsch–Mitzenmacher
  double-hashing scheme so that only two real hashes are computed per
  item.
- **Pure Python.** The package is pure Python with one C-extension
  dependency (`mmh3`). Sketches are intentionally simple, easy to read,
  and easy to subclass.
- **Mergeable.** Every sketch supports a `merge` (or `union`) operation
  for building distributed pipelines.
- **Stable serialization.** Bloom filters and HyperLogLog have versioned
  binary serialization formats.

## References

- B. H. Bloom, *Space/time trade-offs in hash coding with allowable
  errors*, CACM 1970.
- A. Kirsch & M. Mitzenmacher, *Less Hashing, Same Performance*, ESA 2006.
- G. Cormode & S. Muthukrishnan, *An Improved Data Stream Summary: The
  Count-Min Sketch and its Applications*, J. Algorithms 2005.
- P. Flajolet, É. Fusy, O. Gandouet, F. Meunier, *HyperLogLog: the
  analysis of a near-optimal cardinality estimation algorithm*, AofA 2007.
- S. Heule, M. Nunkesser, A. Hall, *HyperLogLog in Practice*, EDBT 2013.
- A. Metwally, D. Agrawal, A. El Abbadi, *Efficient Computation of
  Frequent and Top-k Elements in Data Streams*, ICDT 2005.
- T. Dunning, *The t-digest: Efficient estimates of distributions*,
  Software Impacts 2019.
- A. Z. Broder, *On the resemblance and containment of documents*,
  Compression and Complexity of Sequences 1997.

## License

MIT.
