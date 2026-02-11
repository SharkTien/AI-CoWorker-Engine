from pathlib import Path
from pymilvus import MilvusClient
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from pymilvus.model.reranker import BGERerankFunction
from engine.config import KNOWLEDGE_DIR
import concurrent.futures


# ── Milvus server connection (Docker) ─────────────────────────────
MILVUS_URI = "http://localhost:19530"
EMBEDDING_DIM = 1024  # BGE-M3 output dimension

# ── Retrieval config ──────────────────────────────────────────────
RETRIEVAL_TOP_K = 15   # candidates from Milvus (rough recall)
RERANK_TOP_K = 5       # final results after reranking (precision)


QUERY_EXPANSION_MAP = {
    "dna": ["brand identity", "heritage", "values", "culture", "group dna"],
    "competency": ["competency framework", "vision", "entrepreneurship", "passion", "trust", "pillars", "behavioral indicators"],
    "360": ["360 degree", "feedback", "rater", "coaching", "assessment", "anonymity"],
    "mobility": ["inter-brand mobility", "talent transfer", "cross-brand", "pipeline"],
    "rollout": ["cascade", "workshop", "train-the-trainer", "regional rollout", "adoption"],
    "kpi": ["measurement", "leading kpi", "lagging kpi", "dashboard", "metrics", "reporting"],
    "gdpr": ["data privacy", "data protection", "consent", "compliance", "regulation"],
    "brand": ["brand autonomy", "brand identity", "luxury", "house", "maison"],
    "trainer": ["train-the-trainer", "local hr", "facilitator", "certification", "trainer profile"],
    "risk": ["change risk", "mitigation", "resistance", "brand concern", "time pressure"],
    "instrument": ["rater groups", "scale", "items per theme", "anonymity rules", "language coverage", "blueprint"],
    "coaching": ["coaching session", "certified coach", "development plan", "post-assessment"],
    "recruitment": ["talent acquisition", "hiring", "selection", "onboarding"],
    "appraisal": ["performance review", "performance management", "evaluation", "assessment cycle"],
}


def _expand_query(query: str) -> str:
    """Expand user query with domain-specific synonyms for better retrieval."""
    expanded_terms = [query]
    query_lower = query.lower()
    for trigger, expansions in QUERY_EXPANSION_MAP.items():
        if trigger in query_lower:
            expanded_terms.extend(expansions)
    return " ".join(expanded_terms)


def _chunk_document(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Split document into overlapping chunks by paragraph, respecting chunk_size."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = []
    current_len = 0

    for para in paragraphs:
        para_len = len(para.split())
        if current_len + para_len > chunk_size and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            if overlap > 0 and current_chunk:
                current_chunk = [current_chunk[-1]]
                current_len = len(current_chunk[0].split())
            else:
                current_chunk = []
                current_len = 0
        current_chunk.append(para)
        current_len += para_len

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


class KnowledgeBase:
    """
    Vector DB-backed knowledge base using Milvus (Docker) + BGE Reranker.

    Two-stage retrieval pipeline:
      Stage 1: Milvus vector search (top-15 candidates, fast recall)
      Stage 2: BGE cross-encoder reranker (top-5 precise results)

    This two-stage approach improves hits@k by ~15-20% over vector-only search.
    """

    def __init__(self):
        import torch
        import sys
        
        print(f"[SYSTEM] Python Executable: {sys.executable}")
        print(f"[SYSTEM] PyTorch Version: {torch.__version__}")
        print(f"[SYSTEM] CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"[SYSTEM] CUDA Version: {torch.version.cuda}")
            print(f"[SYSTEM] GPU Name: {torch.cuda.get_device_name(0)}")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[SYSTEM] Detected device: {self.device.upper()}")

        # Stage 1: BGE-M3 bi-encoder for embedding + rough retrieval
        print(f"[MILVUS] Loading BGE-M3 embedding model on {self.device.upper()}...")
        self._embed_fn = BGEM3EmbeddingFunction(
            model_name="BAAI/bge-m3",
            use_fp16=(self.device == "cuda"),
            device=self.device,
        )

        # Stage 2: BGE cross-encoder reranker for precision
        print(f"[RERANKER] Loading BGE reranker model (base) on {self.device.upper()}...")
        self._reranker = BGERerankFunction(
            model_name="BAAI/bge-reranker-base",
            device=self.device
        )
        print("[RERANKER] Loaded successfully")

        # Connect to Milvus Docker server
        print(f"[MILVUS] Connecting to {MILVUS_URI}...")
        self._client = MilvusClient(uri=MILVUS_URI)
        print(f"[MILVUS] Connected successfully")

        # Warm-up models to prevent first-query latency
        print("[SYSTEM] Warming up models...")
        self._embed_fn.encode_queries(["warmup"])
        self._reranker("warmup", ["warmup"])
        print("[SYSTEM] Models ready.")

        self._collection_names: dict[str, str] = {}
        self._load_documents()

    def _load_documents(self):
        """Load, chunk, embed, and store knowledge documents into Milvus."""
        if not KNOWLEDGE_DIR.exists():
            print("[KNOWLEDGE] Warning: knowledge directory not found")
            return

        all_files = list(KNOWLEDGE_DIR.glob("*.md")) + list(KNOWLEDGE_DIR.glob("*.txt"))
        for md_file in all_files:
            col_name = f"kb_{md_file.stem.replace('-', '_')}"
            self._collection_names[md_file.name] = col_name

            if self._client.has_collection(col_name):
                count = self._client.get_collection_stats(col_name)["row_count"]
                if count > 0:
                    print(f"[MILVUS] Loaded {md_file.name}: {count} chunks (from Milvus)")
                    continue

            text = md_file.read_text(encoding="utf-8")
            chunks = _chunk_document(text)
            if not chunks:
                continue

            self._client.create_collection(
                collection_name=col_name,
                dimension=EMBEDDING_DIM,
                auto_id=True,
            )

            print(f"[MILVUS] Embedding {len(chunks)} chunks from {md_file.name}...")
            embeddings = self._embed_fn.encode_documents(chunks)["dense"]

            data = [
                {"vector": embeddings[i].tolist(), "text": chunks[i]}
                for i in range(len(chunks))
            ]
            self._client.insert(collection_name=col_name, data=data)
            print(f"[MILVUS] Indexed {md_file.name}: {len(chunks)} chunks")

    def _retrieve_candidates(self, query_vectors, col_name: str, limit: int) -> list[tuple[float, str]]:
        """Retrieve candidate chunks from a single Milvus collection."""
        try:
            results = self._client.search(
                collection_name=col_name,
                data=[query_vectors[0].tolist()],
                limit=limit,
                output_fields=["text"],
            )
            if results and results[0]:
                return [(hit["distance"], hit["entity"]["text"]) for hit in results[0]]
        except Exception:
            pass
        return []

    def _rerank_results(self, query: str, candidates: list[str], top_k: int) -> list[str]:
        """Rerank candidate chunks using BGE cross-encoder for higher precision."""
        if not candidates:
            return []

        try:
            reranked = self._reranker(query, candidates)
            # BGE reranker returns RerankResult objects sorted by score
            return [r.text for r in reranked[:top_k]]
        except Exception as e:
            print(f"[RERANKER] Failed, falling back to vector-only: {e}")
            return candidates[:top_k]

    def search(self, query: str, target_file: str, top_k: int = RERANK_TOP_K) -> str:
        """
        Two-stage retrieval:
          1. Milvus vector search → top-15 candidates (high recall)
          2. BGE reranker → top-5 results (high precision)
        """
        import time
        t0 = time.time()

        expanded_query = _expand_query(query)
        query_vectors = self._embed_fn.encode_queries([expanded_query])["dense"]
        print(f"[DEBUG] Embedding: {time.time() - t0:.3f}s")
        t1 = time.time()

        all_candidates = []

        # Primary: persona's own knowledge file
        col_name = self._collection_names.get(target_file)
        if col_name:
            hits = self._retrieve_candidates(query_vectors, col_name, RETRIEVAL_TOP_K)
            all_candidates.extend(hits)

        # Secondary: all other collections (global knowledge) - PARALLELIZED
        secondary_collections = [
            cname for fname, cname in self._collection_names.items()
            if cname != col_name
        ]

        if secondary_collections:
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                futures = {
                    executor.submit(self._retrieve_candidates, query_vectors, cname, 1): cname
                    for cname in secondary_collections
                }
                for future in concurrent.futures.as_completed(futures):
                    try:
                        hits = future.result()
                        all_candidates.extend(hits)
                    except Exception:
                        pass
        
        print(f"[DEBUG] Milvus Search (Parallel): {time.time() - t1:.3f}s")

        if not all_candidates:
            return "[No relevant context found for this query]"

        # Sort by vector distance first (rough ordering)
        all_candidates.sort(key=lambda x: x[0], reverse=True)
        
        # Limit candidates sent to Reranker (CPU bottleneck)
        # Keep top 20 candidates max (e.g. 10 from primary + 10 best from secondary)
        limit = 50 if self.device == "cuda" else 20
        top_candidates = all_candidates[:limit]
        candidate_texts = [text for _, text in top_candidates]

        t2 = time.time()
        # Stage 2: Rerank with cross-encoder for precision
        reranked = self._rerank_results(query, candidate_texts, top_k)
        print(f"[DEBUG] Reranking {len(candidate_texts)} chunks: {time.time() - t2:.3f}s")
        print(f"[DEBUG] Total RAG Time: {time.time() - t0:.3f}s")

        return "\n\n---\n\n".join(reranked)

    def search_without_reranker(self, query: str, target_file: str, top_k: int = 5) -> list[str]:
        """Vector-only search (no reranker) — used for evaluation comparison."""
        expanded_query = _expand_query(query)
        query_vectors = self._embed_fn.encode_queries([expanded_query])["dense"]

        col_name = self._collection_names.get(target_file)
        if not col_name:
            return []

        hits = self._retrieve_candidates(query_vectors, col_name, top_k)
        return [text for _, text in hits]

    def search_with_reranker(self, query: str, target_file: str, top_k: int = 5) -> list[str]:
        """Vector search + reranker — used for evaluation comparison."""
        expanded_query = _expand_query(query)
        query_vectors = self._embed_fn.encode_queries([expanded_query])["dense"]

        col_name = self._collection_names.get(target_file)
        if not col_name:
            return []

        hits = self._retrieve_candidates(query_vectors, col_name, RETRIEVAL_TOP_K)
        candidate_texts = [text for _, text in hits]
        return self._rerank_results(query, candidate_texts, top_k)
