import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import json
import re
import PyPDF2
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
import time

MODEL_ID = "mistralai/Mistral-7B-v0.1"
PEFT_ID  = "Moodoxyy/mistral-7b-dsa-finetuned"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


# ============================================================================
# CHUNKING STRATEGY: SEMANTIC CHUNKING
# ============================================================================
#
# HOW IT WORKS — fundamentally different from fixed chunking:
#
#   Fixed chunking  → cuts at character count boundaries (blind to content)
#   Semantic chunking → cuts where the TOPIC CHANGES (content-aware)
#
# Algorithm:
#   1. Split text into individual sentences
#   2. Embed every sentence using SentenceTransformer
#   3. Compute cosine similarity between each consecutive sentence pair
#   4. Find "breakpoints" — places where similarity DROPS below a threshold
#      (low similarity = topic has shifted = good place to start a new chunk)
#   5. Group sentences between breakpoints into chunks
#   6. Merge chunks that are too small into their neighbour
#
# Why this matters for the DBMS PDF:
#   - Each paragraph covers a distinct concept (ACID, normalization, SQL...)
#   - Semantic chunking will detect the topic shift between paragraphs
#     and place boundaries EXACTLY there, instead of cutting mid-paragraph
#   - Expected result: higher Semantic Coherence than both fixed strategies
#
# ============================================================================

def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences using regex.
    Handles common abbreviations and edge cases.
    """
    # Split on . ! ? followed by whitespace and capital letter
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_endings.split(text)

    # Further clean up — remove empty/very short fragments
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]
    return sentences


def compute_similarity_matrix(
    sentences: List[str],
    embedding_model: SentenceTransformer
) -> np.ndarray:
    """
    Embed all sentences and return consecutive cosine similarities.
    Returns array of shape (len(sentences)-1,) where
    similarity[i] = cosine_sim(sentence[i], sentence[i+1])
    """
    if len(sentences) < 2:
        return np.array([])

    embeddings = embedding_model.encode(sentences, convert_to_numpy=True)

    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / (norms + 1e-10)

    # Consecutive dot products = cosine similarities
    similarities = np.array([
        float(np.dot(embeddings[i], embeddings[i + 1]))
        for i in range(len(embeddings) - 1)
    ])
    return similarities


def find_semantic_breakpoints(
    similarities: np.ndarray,
    threshold_percentile: float = 25.0,
    min_similarity_drop: float = 0.15,
) -> List[int]:
    """
    Identify sentence indices where a chunk boundary should be placed.

    Two complementary signals are used:
      1. Percentile threshold: any similarity below the Nth percentile
         of all similarities is flagged as a potential breakpoint.
         Lower percentile = fewer, larger chunks (coarser granularity).
         Higher percentile = more, smaller chunks (finer granularity).

      2. Absolute drop: similarity must also be below (mean - min_similarity_drop)
         to avoid splitting on minor fluctuations in otherwise dense topics.

    Returns list of sentence indices AFTER which a new chunk begins.
    Example: [3, 7] means chunks are sentences [0-3], [4-7], [8-end]
    """
    if len(similarities) == 0:
        return []

    threshold_value = float(np.percentile(similarities, threshold_percentile))
    mean_sim        = float(np.mean(similarities))
    absolute_cutoff = mean_sim - min_similarity_drop

    breakpoints = []
    for i, sim in enumerate(similarities):
        if sim < threshold_value and sim < absolute_cutoff:
            breakpoints.append(i)   # break AFTER sentence i

    return breakpoints


def chunk_text_semantic(
    text: str,
    embedding_model: SentenceTransformer,
    threshold_percentile: float = 25.0,
    min_chunk_size: int = 200,
    max_chunk_size: int = 3000,
    min_similarity_drop: float = 0.15,
) -> Tuple[List[str], List[float]]:
    """
    Semantically chunk text by detecting topic shifts in sentence embeddings.

    Args:
        text:                 Raw document text
        embedding_model:      SentenceTransformer for embedding sentences
        threshold_percentile: Percentile of similarity scores used as
                              breakpoint threshold (default 25 = bottom quartile)
        min_chunk_size:       Minimum chars per chunk — tiny chunks are merged
                              into their neighbour (avoids 1-sentence chunks)
        max_chunk_size:       Maximum chars — oversized chunks are split at
                              the lowest-similarity internal point
        min_similarity_drop:  Minimum absolute drop below mean to trigger a break

    Returns:
        (chunks, boundary_similarities)
        chunks               — list of text chunks
        boundary_similarities — similarity score AT each boundary point
                               (useful for understanding where breaks occurred)
    """
    print(f"\n🧠 Running semantic chunking...")
    print(f"   threshold_percentile={threshold_percentile}, "
          f"min_chunk_size={min_chunk_size}, "
          f"max_chunk_size={max_chunk_size}")

    # Step 1: Sentence splitting
    sentences = split_into_sentences(text)
    print(f"   📝 {len(sentences)} sentences detected")

    if len(sentences) == 0:
        return [], []

    if len(sentences) == 1:
        return [sentences[0]], []

    # Step 2: Embed sentences + compute consecutive similarities
    print(f"   🔢 Embedding {len(sentences)} sentences...")
    t0 = time.time()
    similarities = compute_similarity_matrix(sentences, embedding_model)
    print(f"   ✅ Embeddings done in {(time.time()-t0)*1000:.0f}ms")

    # Step 3: Find breakpoints
    breakpoints = find_semantic_breakpoints(
        similarities,
        threshold_percentile=threshold_percentile,
        min_similarity_drop=min_similarity_drop,
    )
    print(f"   ✂️  {len(breakpoints)} semantic breakpoints found")

    # Step 4: Build initial chunks from breakpoints
    raw_chunks: List[List[str]] = []
    boundary_sims: List[float] = []

    start_idx = 0
    for bp in breakpoints:
        chunk_sentences = sentences[start_idx : bp + 1]
        raw_chunks.append(chunk_sentences)
        boundary_sims.append(float(similarities[bp]))
        start_idx = bp + 1

    # Add final chunk
    if start_idx < len(sentences):
        raw_chunks.append(sentences[start_idx:])

    # Step 5: Convert sentence lists to text
    text_chunks = [" ".join(c) for c in raw_chunks]

    # Step 6: Merge chunks that are too small
    merged_chunks: List[str] = []
    i = 0
    while i < len(text_chunks):
        chunk = text_chunks[i]
        if len(chunk) < min_chunk_size and i + 1 < len(text_chunks):
            # Merge with next chunk
            text_chunks[i + 1] = chunk + " " + text_chunks[i + 1]
        else:
            merged_chunks.append(chunk)
        i += 1

    # Step 7: Split chunks that are too large
    final_chunks: List[str] = []
    for chunk in merged_chunks:
        if len(chunk) <= max_chunk_size:
            final_chunks.append(chunk)
        else:
            # Split oversized chunk by finding its lowest-similarity mid-point
            sub_sentences = split_into_sentences(chunk)
            if len(sub_sentences) <= 2:
                final_chunks.append(chunk)
                continue

            sub_sims  = compute_similarity_matrix(sub_sentences, embedding_model)
            mid_break = int(np.argmin(sub_sims))
            part1 = " ".join(sub_sentences[:mid_break + 1])
            part2 = " ".join(sub_sentences[mid_break + 1:])
            if part1.strip():
                final_chunks.append(part1.strip())
            if part2.strip():
                final_chunks.append(part2.strip())

    # Remove empty chunks
    final_chunks = [c for c in final_chunks if c.strip()]

    print(f"   ✅ {len(final_chunks)} semantic chunks created")
    print(f"   📏 Chunk size range: "
          f"{min(len(c) for c in final_chunks)}–"
          f"{max(len(c) for c in final_chunks)} chars")

    return final_chunks, boundary_sims


# ============================================================================
# METRICS DATACLASSES
# ============================================================================

@dataclass
class ChunkMetrics:
    chunk_index: int
    chunk_size_chars: int
    num_sentences: int                           # semantic chunks vary in sentence count
    boundary_similarity: float                   # similarity score at the chunk boundary
    semantic_coherence_score: float              # avg pairwise cosine sim within chunk
    retrieval_precision_at_k: float              # P@K: fraction of retrieved chunks relevant
    answer_faithfulness_score: float             # cosine sim: answer vs context
    context_recall_score: float                  # fraction of chunk sentences in answer
    retrieval_latency_ms: float
    generation_latency_ms: float

@dataclass
class PipelineMetrics:
    chunking_strategy: str   = "semantic"
    threshold_percentile: float = 25.0
    min_chunk_size: int      = 200
    max_chunk_size: int      = 3000
    total_chunks: int        = 0
    avg_chunk_size_chars: float = 0.0
    avg_sentences_per_chunk: float = 0.0
    total_questions_generated: int = 0
    total_questions_valid: int     = 0
    avg_semantic_coherence: float        = 0.0
    avg_retrieval_precision_at_k: float  = 0.0
    avg_answer_faithfulness: float       = 0.0
    avg_context_recall: float            = 0.0
    avg_retrieval_latency_ms: float      = 0.0
    avg_generation_latency_ms: float     = 0.0
    per_chunk_metrics: List[Dict] = field(default_factory=list)

    def update_averages(self):
        if not self.per_chunk_metrics:
            return
        n = len(self.per_chunk_metrics)
        self.avg_semantic_coherence       = sum(m["semantic_coherence_score"]     for m in self.per_chunk_metrics) / n
        self.avg_retrieval_precision_at_k = sum(m["retrieval_precision_at_k"]     for m in self.per_chunk_metrics) / n
        self.avg_answer_faithfulness      = sum(m["answer_faithfulness_score"]    for m in self.per_chunk_metrics) / n
        self.avg_context_recall           = sum(m["context_recall_score"]         for m in self.per_chunk_metrics) / n
        self.avg_retrieval_latency_ms     = sum(m["retrieval_latency_ms"]         for m in self.per_chunk_metrics) / n
        self.avg_generation_latency_ms    = sum(m["generation_latency_ms"]        for m in self.per_chunk_metrics) / n
        self.avg_chunk_size_chars         = sum(m["chunk_size_chars"]             for m in self.per_chunk_metrics) / n
        self.avg_sentences_per_chunk      = sum(m["num_sentences"]                for m in self.per_chunk_metrics) / n


# ============================================================================
# METRIC CALCULATORS
# ============================================================================

class MetricsCalculator:
    """
    Same 4 metrics as fixed chunking files — fully comparable.

    Semantic chunking advantages expected here:
      METRIC 1 (Coherence): Should be HIGHEST of all three strategies
                            because chunks are explicitly bounded by topic shifts.
      METRIC 2 (P@K):       Should be HIGH — each chunk represents a distinct
                            concept, so retrieved neighbours are genuinely related.
      METRIC 3 (Faithfulness): Depends on model quality, not chunking.
      METRIC 4 (Recall):    Should be HIGHER — cleaner concept boundaries mean
                            questions map more directly to chunk content.
    """

    def __init__(self, embedding_model: SentenceTransformer):
        self.embed = embedding_model

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a, b))

    # ------------------------------------------------------------------
    # METRIC 1 — Chunk Semantic Coherence
    # For semantic chunks this should naturally be higher because the
    # chunker EXPLICITLY ensured topic continuity within each chunk.
    # ------------------------------------------------------------------
    def chunk_semantic_coherence(self, chunk: str) -> float:
        sentences = [
            s.strip() for s in re.split(r'(?<=[.!?])\s+', chunk)
            if len(s.strip()) > 20
        ]
        if len(sentences) < 2:
            return 1.0

        embeddings = self.embed.encode(sentences, convert_to_numpy=True)
        scores = [
            self._cosine(embeddings[i], embeddings[j])
            for i in range(len(embeddings))
            for j in range(i + 1, len(embeddings))
        ]
        return float(np.mean(scores))

    # ------------------------------------------------------------------
    # METRIC 2 — Retrieval Precision@K
    # ------------------------------------------------------------------
    def retrieval_precision_at_k(
        self,
        query_chunk: str,
        retrieved_chunks: List[str],
        relevance_threshold: float = 0.5,
    ) -> float:
        if not retrieved_chunks:
            return 0.0

        query_emb      = self.embed.encode([query_chunk],    convert_to_numpy=True)[0]
        retrieved_embs = self.embed.encode(retrieved_chunks, convert_to_numpy=True)

        relevant = sum(
            1 for emb in retrieved_embs
            if self._cosine(query_emb, emb) >= relevance_threshold
        )
        return relevant / len(retrieved_chunks)

    # ------------------------------------------------------------------
    # METRIC 3 — Answer Faithfulness (RAGAS-style)
    # ------------------------------------------------------------------
    def answer_faithfulness(
        self,
        answer: str,
        context_chunks: List[str],
    ) -> float:
        if not answer or not context_chunks:
            return 0.0

        answer_emb   = self.embed.encode([answer],            convert_to_numpy=True)[0]
        context_text = " ".join(context_chunks)
        context_emb  = self.embed.encode([context_text],      convert_to_numpy=True)[0]

        return self._cosine(answer_emb, context_emb)

    # ------------------------------------------------------------------
    # METRIC 4 — Context Recall
    # ------------------------------------------------------------------
    def context_recall(
        self,
        chunk: str,
        answer: str,
        recall_threshold: float = 0.6,
    ) -> float:
        if not answer:
            return 0.0

        chunk_sentences = [
            s.strip() for s in re.split(r'(?<=[.!?])\s+', chunk)
            if len(s.strip()) > 20
        ]
        if not chunk_sentences:
            return 0.0

        answer_emb = self.embed.encode([answer],          convert_to_numpy=True)[0]
        chunk_embs = self.embed.encode(chunk_sentences,   convert_to_numpy=True)

        recalled = sum(
            1 for emb in chunk_embs
            if self._cosine(answer_emb, emb) >= recall_threshold
        )
        return recalled / len(chunk_sentences)


# ============================================================================
# RAG RETRIEVER
# ============================================================================

class RAGRetriever:
    def __init__(self, embedding_model: SentenceTransformer):
        print(f"\n🔍 Initializing RAG Retriever...")
        self.embedding_model = embedding_model
        self.chunks:     List[str]            = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        print("✅ RAG Retriever initialized")

    def build_index(self, chunks: List[str]):
        print(f"\n📚 Building FAISS index from {len(chunks)} chunks...")
        self.chunks     = chunks
        self.embeddings = self.embedding_model.encode(
            chunks, show_progress_bar=True, convert_to_numpy=True
        )
        dimension  = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings)
        print(f"✅ Index built with {len(chunks)} chunks")

    def retrieve(
        self, query: str, top_k: int = 3
    ) -> Tuple[List[str], np.ndarray]:
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        query_emb          = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, top_k)
        return [self.chunks[i] for i in indices[0]], distances[0]

    def retrieve_diverse(
        self, query: str, top_k: int = 5, diversity_threshold: float = 0.7
    ) -> List[str]:
        """
        For semantic chunks diversity filtering is especially valuable:
        since chunks are already topically distinct, this prevents
        retrieving slightly different phrasings of the same concept.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        query_emb          = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, top_k * 3)

        selected: List[str] = []
        for idx in indices[0]:
            if len(selected) >= top_k:
                break
            candidate  = self.chunks[idx]
            is_diverse = all(
                len(set(candidate.split()) & set(s.split())) /
                max(1, min(len(candidate.split()), len(s.split()))) < diversity_threshold
                for s in selected
            )
            if is_diverse:
                selected.append(candidate)
        return selected


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    print("\n" + "="*70)
    print("🧠 Loading Moodoxyy/mistral-7b-dsa-finetuned")
    print("="*70)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    print("✅ Tokenizer loaded")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        quantization_config=bnb_config,
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    print("✅ Base model loaded")

    model = PeftModel.from_pretrained(model, PEFT_ID)
    model.eval()
    print(f"✅ Fine-tuned adapter loaded on: {model.device}")
    return model, tokenizer


# ============================================================================
# PDF PROCESSING
# ============================================================================

def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    print(f"\n📄 Extracting text from: {pdf_path}")
    text = ""
    try:
        with open(pdf_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            print(f"📖 Total pages: {len(reader.pages)}")
            for page in reader.pages:
                text += page.extract_text() + "\n\n"
        print(f"✅ Extracted {len(text)} characters")
    except Exception as e:
        print(f"❌ Error reading PDF: {e}")
        return None
    return text


# ============================================================================
# MCQ GENERATION
# ============================================================================

def create_rag_enhanced_prompt(
    main_content:     str,
    related_contexts: List[str],
    difficulty:       str = "medium",
    num_questions:    int = 1,
) -> str:
    context_summary = "\n\n".join(
        [f"Related Context {i+1}:\n{ctx[:500]}..."
         for i, ctx in enumerate(related_contexts)]
    )
    return f"""You are an expert at creating high-quality multiple choice questions.

Main Content:
{main_content}

Additional Related Information:
{context_summary}

Task: Generate {num_questions} high-quality multiple choice question(s) based on the main content above.
Use the additional related information to create more comprehensive and contextual questions.

Difficulty: {difficulty}

Requirements:
- Questions should test deep understanding, not just recall
- Options should be plausible and challenging
- Avoid placeholder text or generic questions
- Ensure all 4 options (A, B, C, D) are meaningful and distinct

Format each question EXACTLY as follows:
Question: [specific, clear question text]
A) [option A]
B) [option B]
C) [option C]
D) [option D]
Correct Answer: [A/B/C/D]
Explanation: [detailed explanation of why the answer is correct]

---
"""


def generate_mcqs_with_rag(
    model,
    tokenizer,
    retriever:     RAGRetriever,
    chunk:         str,
    chunk_idx:     int,
    difficulty:    str   = "medium",
    num_questions: int   = 1,
    max_length:    int   = 1024,
    temperature:   float = 0.7,
) -> Tuple[str, List[str], float]:
    """Returns (mcq_text, retrieved_chunks, retrieval_latency_ms)."""

    t0 = time.time()
    related_chunks       = retriever.retrieve_diverse(chunk, top_k=3, diversity_threshold=0.6)
    retrieval_latency_ms = (time.time() - t0) * 1000

    prompt = create_rag_enhanced_prompt(
        main_content=chunk[:1500],
        related_contexts=related_chunks,
        difficulty=difficulty,
        num_questions=num_questions,
    )

    inputs = tokenizer(
        prompt, return_tensors="pt", padding=True,
        truncation=True, max_length=2048
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            num_return_sequences=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    mcq_text       = generated_text[len(prompt):].strip()
    return mcq_text, related_chunks, retrieval_latency_ms


# ============================================================================
# PARSING & VALIDATION
# ============================================================================

def parse_mcqs(mcq_text: str) -> List[Dict]:
    questions = []
    for block in mcq_text.split("---"):
        block = block.strip()
        if not block:
            continue
        mcq: Dict = {}

        q_match = re.search(r'Question:\s*(.+?)(?=\n[A-D]\))', block, re.DOTALL)
        if q_match:
            mcq['question'] = q_match.group(1).strip()

        options: Dict[str, str] = {}
        for letter in ['A', 'B', 'C', 'D']:
            pat = rf'{letter}\)\s*(.+?)(?=\n[A-D]\)|\nCorrect Answer:|\nAnswer:|\nExplanation:|$)'
            m   = re.search(pat, block, re.DOTALL)
            if m:
                opt = m.group(1).strip()
                opt = re.sub(r'\n?Answer:\s*[A-D]\).*$', '', opt, flags=re.DOTALL).strip()
                options[letter] = opt
        mcq['options'] = options

        ans = re.search(r'Correct Answer:\s*([A-D])', block, re.IGNORECASE)
        if ans:
            mcq['correct_answer'] = ans.group(1).upper()
        else:
            ans = re.search(r'Answer:\s*([A-D])\)?', block, re.IGNORECASE)
            if ans:
                mcq['correct_answer'] = ans.group(1).upper()

        exp = re.search(
            r'Explanation:\s*(.+?)(?=\n\nQuestion:|\n---|\Z)',
            block, re.DOTALL | re.IGNORECASE
        )
        if exp:
            mcq['explanation'] = exp.group(1).strip()

        if mcq.get('question') and mcq.get('options'):
            if 'explanation' not in mcq or not mcq['explanation']:
                mcq['explanation'] = "No explanation provided."
            questions.append(mcq)
    return questions


def clean_and_validate_mcqs(questions: List[Dict]) -> List[Dict]:
    cleaned = []
    placeholder_patterns = [
        r'\[.*?\]',
        r'Based on the (above|given) content',
        r'generate (a|another) (multiple choice )?question',
        r'specific, clear question text',
    ]

    for i, mcq in enumerate(questions, 1):
        if not mcq.get('question'):
            continue

        q = mcq['question'].strip()
        if any(re.search(p, q, re.IGNORECASE) for p in placeholder_patterns):
            print(f"❌ Q{i}: Placeholder text detected, skipping.")
            continue
        if len(q) < 20:
            print(f"❌ Q{i}: Question too short, skipping.")
            continue

        cleaned_opts: Dict[str, str] = {}
        for letter in ['A', 'B', 'C', 'D']:
            if letter not in mcq.get('options', {}):
                continue
            opt = re.sub(
                r'\s*Answer:.*$', '', mcq['options'][letter], flags=re.IGNORECASE
            ).strip()
            if re.match(r'^\[option [A-D]\]$', opt, re.IGNORECASE) or len(opt) < 2:
                continue
            if opt not in cleaned_opts.values():
                cleaned_opts[letter] = opt

        if len(cleaned_opts) < 2:
            print(f"❌ Q{i}: Insufficient options, skipping.")
            continue

        ans     = mcq.get('correct_answer', '').upper()
        correct = ans if ans in cleaned_opts else list(cleaned_opts.keys())[0]

        expl = mcq.get('explanation', '').strip()
        expl = re.sub(r'\n\nQuestion:.*$', '', expl, flags=re.DOTALL)
        if len(expl) < 10:
            expl = f"The correct answer is {correct}."

        cleaned.append({
            'question':       q,
            'options':        cleaned_opts,
            'correct_answer': correct,
            'explanation':    expl,
        })
        print(f"✅ Q{i}: Validated")
    return cleaned


# ============================================================================
# OUTPUT HELPERS
# ============================================================================

def display_mcqs(questions: List[Dict]):
    if not questions:
        print("\n⚠️  No valid questions to display!")
        return
    print("\n" + "="*70)
    print("📋 Generated MCQs")
    print("="*70 + "\n")
    for i, mcq in enumerate(questions, 1):
        print(f"Question {i}: {mcq.get('question')}")
        for letter, opt in mcq.get('options', {}).items():
            print(f"  {letter}) {opt}")
        print(f"\n  ✅ Correct Answer : {mcq.get('correct_answer')}")
        print(f"  💡 Explanation    : {mcq.get('explanation')}")
        print("\n" + "-"*70 + "\n")


def print_metrics_report(pipeline_metrics: PipelineMetrics):
    print("\n" + "="*70)
    print("📊 EVALUATION METRICS REPORT — Semantic Chunking")
    print("="*70)
    print(f"  Chunking Strategy          : {pipeline_metrics.chunking_strategy}")
    print(f"  Threshold Percentile       : {pipeline_metrics.threshold_percentile}")
    print(f"  Min / Max Chunk Size       : {pipeline_metrics.min_chunk_size} / "
          f"{pipeline_metrics.max_chunk_size} chars")
    print(f"  Total Chunks               : {pipeline_metrics.total_chunks}")
    print(f"  Avg Chunk Size             : {pipeline_metrics.avg_chunk_size_chars:.0f} chars")
    print(f"  Avg Sentences / Chunk      : {pipeline_metrics.avg_sentences_per_chunk:.1f}")
    print(f"  Questions Generated        : {pipeline_metrics.total_questions_generated}")
    print(f"  Questions Valid            : {pipeline_metrics.total_questions_valid}")
    if pipeline_metrics.total_questions_generated > 0:
        rate = pipeline_metrics.total_questions_valid / pipeline_metrics.total_questions_generated * 100
        print(f"  Valid Rate                 : {rate:.1f}%")
    print()
    print("  ── Retrieval & Chunk Quality ──────────────────────────────────────")
    print(f"  Chunk Semantic Coherence   : {pipeline_metrics.avg_semantic_coherence:.4f}  "
          f"(1.0 = perfect internal coherence)")
    print(f"  Retrieval Precision@K      : {pipeline_metrics.avg_retrieval_precision_at_k:.4f}  "
          f"(1.0 = all retrieved chunks relevant)")
    print()
    print("  ── Answer Quality ─────────────────────────────────────────────────")
    print(f"  Answer Faithfulness        : {pipeline_metrics.avg_answer_faithfulness:.4f}  "
          f"(1.0 = fully grounded in context)")
    print(f"  Context Recall             : {pipeline_metrics.avg_context_recall:.4f}  "
          f"(1.0 = all context sentences recalled)")
    print()
    print("  ── Latency ────────────────────────────────────────────────────────")
    print(f"  Avg Retrieval Latency      : {pipeline_metrics.avg_retrieval_latency_ms:.1f} ms")
    print(f"  Avg Generation Latency     : {pipeline_metrics.avg_generation_latency_ms:.1f} ms")
    print()
    print("  ── Semantic Chunking Note ─────────────────────────────────────────")
    print(f"  Chunks are variable-size, bounded by topic-shift detection.")
    print(f"  Higher coherence than fixed chunking is expected by design.")
    print(f"  Compare coherence score vs fixed strategies to validate.")
    print("="*70 + "\n")


def save_outputs(
    questions:        List[Dict],
    pipeline_metrics: PipelineMetrics,
    mcq_file:         str,
    metrics_file:     str,
):
    with open(mcq_file, 'w', encoding='utf-8') as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    print(f"💾 MCQs saved       → {mcq_file}")

    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(asdict(pipeline_metrics), f, indent=2, ensure_ascii=False)
    print(f"💾 Metrics saved    → {metrics_file}")


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def generate_mcqs_semantic_chunking(
    model,
    tokenizer,
    pdf_path:             str,
    difficulty:           str           = "medium",
    questions_per_chunk:  int           = 2,
    threshold_percentile: float         = 25.0,
    min_chunk_size:       int           = 200,
    max_chunk_size:       int           = 3000,
    min_similarity_drop:  float         = 0.15,
    max_chunks:           Optional[int] = None,
    mcq_output_file:      Optional[str] = None,
    metrics_output_file:  Optional[str] = None,
) -> Tuple[List[Dict], PipelineMetrics]:
    """
    End-to-end semantic chunking pipeline.

    Key difference from fixed chunking:
      - Chunk boundaries are decided by embedding similarity, not char count
      - Each chunk represents one coherent topic
      - Variable chunk sizes (some topics need more sentences than others)
      - Embedding model is used TWICE: once for chunking, once for RAG/metrics
        (shared to avoid loading it twice)

    Tuning threshold_percentile:
      - Lower (e.g. 10) → fewer, larger chunks → coarser topic grouping
      - Higher (e.g. 40) → more, smaller chunks → finer topic separation
      - For the DBMS PDF, 25 is a good starting point (one chunk per concept)

    Returns:
        (all_valid_questions, pipeline_metrics)
    """
    print("\n" + "="*70)
    print("🚀 Semantic Chunking — RAG MCQ Pipeline with Metrics")
    print(f"   threshold_percentile={threshold_percentile}  "
          f"min_chunk={min_chunk_size}  max_chunk={max_chunk_size}")
    print("="*70)

    # ── Shared embedding model (used for chunking AND RAG AND metrics) ──────
    print(f"\n🔗 Loading shared embedding model: {EMBEDDING_MODEL_NAME}")
    shared_embed = SentenceTransformer(EMBEDDING_MODEL_NAME)
    metrics_calc = MetricsCalculator(shared_embed)

    # ── PDF extraction ───────────────────────────────────────────────────────
    pdf_text = extract_text_from_pdf(pdf_path)
    if not pdf_text:
        print("❌ Failed to extract text from PDF.")
        return [], PipelineMetrics()

    # ── Semantic chunking ────────────────────────────────────────────────────
    chunks, boundary_sims = chunk_text_semantic(
        text=pdf_text,
        embedding_model=shared_embed,
        threshold_percentile=threshold_percentile,
        min_chunk_size=min_chunk_size,
        max_chunk_size=max_chunk_size,
        min_similarity_drop=min_similarity_drop,
    )

    if not chunks:
        print("❌ No chunks produced. Try adjusting threshold_percentile.")
        return [], PipelineMetrics()

    # ── RAG index ────────────────────────────────────────────────────────────
    retriever = RAGRetriever(shared_embed)
    retriever.build_index(chunks)

    # ── Limit chunks ─────────────────────────────────────────────────────────
    if max_chunks:
        chunks = chunks[:max_chunks]
    print(f"📊 Processing {len(chunks)} chunk(s)")

    # ── Pipeline metrics object ──────────────────────────────────────────────
    pipeline_metrics = PipelineMetrics(
        chunking_strategy="semantic",
        threshold_percentile=threshold_percentile,
        min_chunk_size=min_chunk_size,
        max_chunk_size=max_chunk_size,
        total_chunks=len(chunks),
    )

    all_questions: List[Dict] = []
    total_parsed = 0

    # ── Per-chunk loop ───────────────────────────────────────────────────────
    for i, chunk in enumerate(chunks, 1):
        print(f"\n{'='*70}")
        print(f"🔄 Processing Chunk {i}/{len(chunks)}  "
              f"[{len(chunk)} chars]")
        print(f"{'='*70}")

        # Count sentences in this chunk
        num_sentences = len([
            s for s in re.split(r'(?<=[.!?])\s+', chunk)
            if len(s.strip()) > 20
        ])

        # Boundary similarity for this chunk (similarity score that triggered
        # the break BEFORE this chunk — 0.0 for the first chunk)
        boundary_sim = float(boundary_sims[i - 2]) if i >= 2 and len(boundary_sims) >= i - 1 else 0.0

        # ── METRIC 1: Chunk Semantic Coherence ────────────────────────────
        coherence = metrics_calc.chunk_semantic_coherence(chunk)
        print(f"  📐 Semantic Coherence : {coherence:.4f}  "
              f"(sentences={num_sentences}, boundary_sim={boundary_sim:.4f})")

        # ── MCQ Generation + Retrieval ────────────────────────────────────
        try:
            t_gen_start = time.time()
            mcq_text, retrieved_chunks, retrieval_latency_ms = generate_mcqs_with_rag(
                model=model,
                tokenizer=tokenizer,
                retriever=retriever,
                chunk=chunk,
                chunk_idx=i,
                difficulty=difficulty,
                num_questions=questions_per_chunk,
                max_length=1024,
                temperature=0.7,
            )
            generation_latency_ms = (time.time() - t_gen_start) * 1000 - retrieval_latency_ms

            # ── METRIC 2: Retrieval Precision@K ───────────────────────────
            precision_at_k = metrics_calc.retrieval_precision_at_k(chunk, retrieved_chunks)
            print(f"  🎯 Retrieval P@K     : {precision_at_k:.4f}")

            # ── Parse & validate ──────────────────────────────────────────
            raw_questions  = parse_mcqs(mcq_text)
            total_parsed  += len(raw_questions)
            valid_questions = clean_and_validate_mcqs(raw_questions)
            all_questions.extend(valid_questions)

            answer_text = " ".join([
                f"{q['question']} {q.get('explanation', '')}"
                for q in valid_questions
            ]) if valid_questions else ""

            # ── METRIC 3: Answer Faithfulness ─────────────────────────────
            faithfulness = metrics_calc.answer_faithfulness(answer_text, retrieved_chunks)
            print(f"  🤝 Faithfulness      : {faithfulness:.4f}")

            # ── METRIC 4: Context Recall ──────────────────────────────────
            recall = metrics_calc.context_recall(chunk, answer_text)
            print(f"  🔁 Context Recall    : {recall:.4f}")

        except Exception as e:
            print(f"❌ Error on chunk {i}: {e}")
            precision_at_k        = 0.0
            faithfulness          = 0.0
            recall                = 0.0
            retrieval_latency_ms  = 0.0
            generation_latency_ms = 0.0

        # ── Record per-chunk metrics ──────────────────────────────────────
        chunk_metrics = ChunkMetrics(
            chunk_index=i,
            chunk_size_chars=len(chunk),
            num_sentences=num_sentences,
            boundary_similarity=boundary_sim,
            semantic_coherence_score=coherence,
            retrieval_precision_at_k=precision_at_k,
            answer_faithfulness_score=faithfulness,
            context_recall_score=recall,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
        )
        pipeline_metrics.per_chunk_metrics.append(asdict(chunk_metrics))

    # ── Finalise pipeline metrics ─────────────────────────────────────────────
    pipeline_metrics.total_questions_generated = total_parsed
    pipeline_metrics.total_questions_valid     = len(all_questions)
    pipeline_metrics.update_averages()

    # ── Display ───────────────────────────────────────────────────────────────
    display_mcqs(all_questions)
    print_metrics_report(pipeline_metrics)

    # ── Save ──────────────────────────────────────────────────────────────────
    pdf_stem     = Path(pdf_path).stem
    mcq_file     = mcq_output_file     or f"{pdf_stem}_mcqs_semantic.json"
    metrics_file = metrics_output_file or f"{pdf_stem}_metrics_semantic.json"
    save_outputs(all_questions, pipeline_metrics, mcq_file, metrics_file)

    print(f"\n✨ Done! {len(all_questions)} valid MCQs, metrics saved.")
    return all_questions, pipeline_metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    model, tokenizer = load_model()

    pdf_path = "chunking_test_document.pdf"   # ← replace with your PDF

    questions, metrics = generate_mcqs_semantic_chunking(
        model=model,
        tokenizer=tokenizer,
        pdf_path=pdf_path,
        difficulty="medium",
        questions_per_chunk=2,

        # ── Semantic chunking parameters ──────────────────────────────────
        # threshold_percentile: lower = fewer larger chunks, higher = more smaller chunks
        # Start with 25 for the DBMS PDF (one chunk ≈ one concept)
        threshold_percentile=25.0,
        min_chunk_size=200,       # merge chunks smaller than this
        max_chunk_size=3000,      # split chunks larger than this
        min_similarity_drop=0.15, # min drop below mean to trigger boundary

        max_chunks=None,          # None = process all chunks
    )

    print(f"\n🎉 Pipeline complete — {len(questions)} MCQs, metrics saved.")

    # ── Quick parameter sensitivity guide ─────────────────────────────────
    # For FEWER, LARGER chunks (one chunk per major section):
    #   threshold_percentile=15, min_chunk_size=500
    #
    # For MORE, SMALLER chunks (one chunk per paragraph):
    #   threshold_percentile=40, min_chunk_size=100
    #
    # For very dense technical PDFs:
    #   min_similarity_drop=0.10  (more sensitive to topic shifts)