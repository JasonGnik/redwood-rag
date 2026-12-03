create index if not exists firstagent_vector_candidates on public.chunks
using hnsw ((extensions.binary_quantize(embedding)::bit(384)) extensions.bit_hamming_ops)
with (m=12, ef_construction=48);
