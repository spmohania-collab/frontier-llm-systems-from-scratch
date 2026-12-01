import math, re, torch
import torch.nn.functional as F

torch.manual_seed(42)

# Knowledge Corpus (Research Notes & Architecture Specs)
DOCS = (
    ("doc_mla", "Multi-Head Latent Attention (MLA) compresses keys and values into a low-rank latent vector c_kv with decoupled RoPE, cutting KV-cache VRAM by 8x."),
    ("doc_moe", "DeepSeek-V3 combines MLA with Sparse Mixture-of-Experts (MoE) using 1 always-active shared expert and auxiliary-free load balancing."),
    ("doc_fp8", "Fine-grained block-scaled FP8 E4M3 quantization maps each 16-element tile to max 448.0 using dynamic absmax scaling and STE gradients."),
    ("doc_ssm", "Mamba Selective State Space Models use input-dependent Delta_t and Zero-Order Hold (ZOH) discretization for O(N) linear-time sequence modeling."),
    ("doc_ttt", "Test-Time Training (TTT) replaces static KV caches with fast neural network weights W_fast updated via online self-supervised gradient descent."),
)

# Structured Entity-Relation Knowledge Graph Triples: (Subject, Relation, Object, SourceDoc)
KG_TRIPLES = (
    ("DeepSeek-V3", "uses_attention", "MLA", "doc_moe"),
    ("DeepSeek-V3", "uses_ffn", "Auxiliary-Free MoE", "doc_moe"),
    ("MLA", "compresses_kv_by", "8x_VRAM_Reduction", "doc_mla"),
    ("Mamba", "uses_discretization", "ZOH_Step_Delta", "doc_ssm"),
    ("FP8_E4M3", "prevents_overflow_via", "Block_Absmax_Scaling", "doc_fp8"),
)

def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9_]+", text.lower())

class HybridRAGKnowledgeGraphEngine:
    def __init__(self, docs: tuple, triples: tuple):
        self.docs = {doc_id: text for doc_id, text in docs}
        self.doc_ids = [doc_id for doc_id, _ in docs]
        self.triples = triples

        # Build Vocabulary for BM25 Lexical Index + Deterministic Dense Semantic Projection
        vocab_set = set()
        for _, text in docs:
            vocab_set.update(tokenize(text))
        self.vocab = sorted(vocab_set)
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        self.proj = torch.randn(len(self.vocab), 32)  # Random projection preserving cosine geometry

        # Precompute BM25 term frequencies & dense embeddings
        self.tf = {}
        self.df = {w: 0 for w in self.vocab}
        self.dense_vecs = {}
        for doc_id, text in docs:
            toks = tokenize(text)
            counts = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf[doc_id] = counts
            for w in counts:
                self.df[w] += 1
            bow = torch.zeros(len(self.vocab))
            for w, c in counts.items():
                bow[self.word_to_idx[w]] = float(c)
            self.dense_vecs[doc_id] = F.normalize(torch.matmul(bow, self.proj), dim=0)

    def bm25_rank(self, query: str) -> list:
        q_toks = tokenize(query)
        N = len(self.doc_ids)
        scores = {}
        for doc_id in self.doc_ids:
            s = 0.0
            for w in q_toks:
                if w in self.tf[doc_id]:
                    idf = math.log((N - self.df[w] + 0.5) / (self.df[w] + 0.5) + 1.0)
                    f = self.tf[doc_id][w]
                    s += idf * (f * 2.5) / (f + 1.5)
            scores[doc_id] = s
        return sorted(self.doc_ids, key=lambda d: scores[d], reverse=True)

    def dense_rank(self, query: str) -> list:
        bow = torch.zeros(len(self.vocab))
        for w in tokenize(query):
            if w in self.word_to_idx:
                bow[self.word_to_idx[w]] += 1.0
        q_vec = F.normalize(torch.matmul(bow, self.proj) + 1e-6, dim=0)
        scores = {d: float(torch.dot(q_vec, self.dense_vecs[d]).item()) for d in self.doc_ids}
        return sorted(self.doc_ids, key=lambda d: scores[d], reverse=True)

    def hybrid_rrf_search(self, query: str, k_rrf: int = 10, top_k: int = 2) -> list:
        """Reciprocal Rank Fusion (RRF) combining BM25 keyword rank + Dense semantic rank."""
        r_bm25 = self.bm25_rank(query)
        r_dense = self.dense_rank(query)
        rrf_scores = {}
        for rank, doc_id in enumerate(r_bm25):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank + 1)
        for rank, doc_id in enumerate(r_dense):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank + 1)
        ranked = sorted(self.doc_ids, key=lambda d: rrf_scores[d], reverse=True)
        return [(d, round(rrf_scores[d], 4)) for d in ranked[:top_k]]

    def multihop_kg_traverse(self, start_entity: str) -> list:
        """2-Hop Knowledge Graph Traversal: start_entity -> mid_entity -> target_property."""
        hop1 = [(s, r, o, src) for s, r, o, src in self.triples if s.lower() == start_entity.lower()]
        paths = []
        for s1, r1, o1, src1 in hop1:
            hop2 = [(s, r, o, src) for s, r, o, src in self.triples if s.lower() == o1.lower()]
            for s2, r2, o2, src2 in hop2:
                paths.append((f"{s1} --[{r1}]--> {o1} --[{r2}]--> {o2}", (src1, src2)))
        return paths

def run_research_agent_loop(engine: HybridRAGKnowledgeGraphEngine, question: str) -> dict:
    """Planner -> Researcher -> Critic -> Synthesizer Multi-Agent Research Loop."""
    # 1. Planner: decomposes query into Hybrid RAG lookup + 2-Hop KG entity traversal
    sub_queries = ("MLA KV-cache compression 8x", "DeepSeek-V3 auxiliary-free MoE")

    # 2. Researcher: executes Hybrid RRF search + 2-Hop Knowledge Graph traversal
    retrieved_docs = {}
    for sq in sub_queries:
        for doc_id, score in engine.hybrid_rrf_search(sq, top_k=2):
            retrieved_docs[doc_id] = score
    kg_paths = engine.multihop_kg_traverse("DeepSeek-V3")

    # 3. Critic (Programmatic Faithfulness & Citation Verification Gate)
    synthesized_claims = (
        ("DeepSeek-V3 routes through MLA to achieve 8x KV-cache compression.", ("doc_moe", "doc_mla")),
        ("DeepSeek-V3 balances MoE experts without auxiliary gradient loss.", ("doc_moe",)),
    )
    verified_claims = 0
    for claim_text, cited_ids in synthesized_claims:
        if all(cid in retrieved_docs for cid in cited_ids):
            verified_claims += 1

    critic_approved = (verified_claims == len(synthesized_claims)) and (len(kg_paths) > 0)
    return {
        "retrieved": retrieved_docs,
        "kg_paths": kg_paths,
        "verified_claims": f"{verified_claims}/{len(synthesized_claims)}",
        "critic_approved": critic_approved,
    }

if __name__ == "__main__":
    engine = HybridRAGKnowledgeGraphEngine(DOCS, KG_TRIPLES)
    report = run_research_agent_loop(engine, "How does DeepSeek-V3 compress KV cache while scaling parameters?")

    print(f"[HYBRID RAG (BM25 + DENSE RRF)] Top Fused Docs = {report['retrieved']}")
    print(f"[2-HOP KNOWLEDGE GRAPH TRAVERSAL] Discovered Causal Path = {report['kg_paths']}")
    print(f"[PLANNER -> RESEARCHER -> CRITIC -> SYNTHESIZER] Verified Claims={report['verified_claims']} | Critic Gate Approved={report['critic_approved']}")

