# Matching-engine benchmark

- Generated: 2026-12-05T14:41:00.548743+00:00
- Python 3.14.6 on Windows-11-10.0.26100-SP0
- Logical CPUs: 12
- Buildings per dataset: 10,000

| engine | seconds | speed-up vs reference |
|---|---:|---:|
| reference (original) | 74.983 | 1.00x |
| fast, sequential | 2.130 | 35.20x |
| fast, 8 threads | 1.076 | 69.69x |

Optimized vs reference equivalence: **PASS**

## Peak Python memory (separate smaller run)

- Buildings: 1,600 per dataset
- Reference engine: 15.9 MB
- Optimized engine: 15.8 MB

## Numba pair-metric kernel

- Numba available: True
- Candidate pairs: 200,000
- First call (JIT compile or cache load): 0.0029 s
- Warm Numba execution: 0.0031 s
- NumPy fallback: 0.0121 s
- Warm kernel speed-up: 3.90x

The benchmark measures a synthetic regular city grid; real-data timings
depend on geometry complexity, overlaps, and storage speed.