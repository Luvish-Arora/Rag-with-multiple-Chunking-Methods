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
PEFT_ID = "Moodoxyy/mistral-7b-dsa-finetuned"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"  # shared across RAG + metrics


# ============================================================================
# CHUNKING STRATEGY: FIXED SIZE — WITH OVERLAP
# ============================================================================

def chunk_text_fixed_with_overlap(
    text: str, chunk_size: int = 2000, overlap: int = 200
) -> List[str]:
    """
    Split text into fixed-size chunks WITH overlap.

    How overlap works:
      - Chunk 1 covers characters [0 : chunk_size]
      - Chunk 2 covers characters [chunk_size - overlap : 2*chunk_size - overlap]
      - Each chunk therefore SHARES `overlap` characters with the previous chunk.

    This means context near a boundary appears in BOTH adjacent chunks,
    reducing the chance that a retrieval query misses relevant context
    that falls at a chunk edge.

    Soft boundary: tries to break at the last sentence/newline within the
    window, but the overlap is always preserved regardless of where the
    soft break falls.
    """
    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]

        # Soft boundary — only applied when not at document end
        if end < text_len:
            last_period  = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            break_point  = max(last_period, last_newline)

            if break_point > chunk_size // 2:
                chunk = chunk[:break_point + 1]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        # WITH overlap: next chunk starts overlap chars BEFORE current end
        # so the tail of the current chunk is repeated at the head of the next
        advance = len(chunk) - overlap
        if advance <= 0:
            # Safety: avoid infinite loop if chunk is tiny
            advance = max(1, len(chunk))
        start = start + advance

    return chunks


# ============================================================================
# METRICS DATACLASSES
# ============================================================================

@dataclass
class ChunkMetrics:
    chunk_index: int
    chunk_size_chars: int
    overlap_chars: int                           # actual overlap used
    semantic_coherence_score: float              # avg pairwise cosine sim within chunk
    retrieval_precision_at_k: float              # P@K: fraction of retrieved chunks relevant
    answer_faithfulness_score: float             # cosine sim: answer vs context
    context_recall_score: float                  # fraction of chunk sentences recalled in answer
    retrieval_latency_ms: float
    generation_latency_ms: float

@dataclass
class PipelineMetrics:
    chunking_strategy: str = "fixed_with_overlap"
    chunk_size: int = 2000
    overlap: int = 200
    total_chunks: int = 0
    total_questions_generated: int = 0
    total_questions_valid: int = 0
    avg_semantic_coherence: float = 0.0
    avg_retrieval_precision_at_k: float = 0.0
    avg_answer_faithfulness: float = 0.0
    avg_context_recall: float = 0.0
    avg_retrieval_latency_ms: float = 0.0
    avg_generation_latency_ms: float = 0.0
    per_chunk_metrics: List[Dict] = field(default_factory=list)

    def update_averages(self):
        if not self.per_chunk_metrics:
            return
        n = len(self.per_chunk_metrics)
        self.avg_semantic_coherence       = sum(m["semantic_coherence_score"]      for m in self.per_chunk_metrics) / n
        self.avg_retrieval_precision_at_k = sum(m["retrieval_precision_at_k"]      for m in self.per_chunk_metrics) / n
        self.avg_answer_faithfulness      = sum(m["answer_faithfulness_score"]      for m in self.per_chunk_metrics) / n
        self.avg_context_recall           = sum(m["context_recall_score"]           for m in self.per_chunk_metrics) / n
        self.avg_retrieval_latency_ms     = sum(m["retrieval_latency_ms"]           for m in self.per_chunk_metrics) / n
        self.avg_generation_latency_ms    = sum(m["generation_latency_ms"]          for m in self.per_chunk_metrics) / n


# ============================================================================
# METRIC CALCULATORS  (sentence-transformer based — no extra model needed)
# ============================================================================

class MetricsCalculator:
    """
    Computes 4 evaluation metrics using the shared SentenceTransformer.
    No LLM-as-judge: all scoring via cosine similarity of embeddings.

    Note on overlap effect on metrics:
      - Semantic Coherence may be slightly HIGHER with overlap because the
        shared tail/head sentences are topically continuous.
      - Retrieval Precision@K may be HIGHER because overlapping chunks give
        FAISS more vectors near every boundary, reducing retrieval gaps.
      - Faithfulness and Recall depend more on generation quality but
        benefit from richer context supplied by overlap.
    """

    def __init__(self, embedding_model: SentenceTransformer):
        self.embed = embedding_model

    def _cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        a = a / (np.linalg.norm(a) + 1e-10)
        b = b / (np.linalg.norm(b) + 1e-10)
        return float(np.dot(a, b))

    # ------------------------------------------------------------------
    # METRIC 1 — Chunk Semantic Coherence
    # Avg pairwise cosine similarity between all sentence embeddings
    # within the chunk.
    # With overlap: shared sentences at boundaries pull this score UP
    # because they bridge two topically related regions.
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
    # Fraction of the top-K retrieved chunks that are semantically
    # relevant to the query chunk (cosine sim >= relevance_threshold).
    # With overlap: more chunks in the index near each boundary →
    # retrieval tends to surface more genuinely relevant neighbours.
    # ------------------------------------------------------------------
    def retrieval_precision_at_k(
        self,
        query_chunk: str,
        retrieved_chunks: List[str],
        relevance_threshold: float = 0.5,
    ) -> float:
        if not retrieved_chunks:
            return 0.0

        query_emb      = self.embed.encode([query_chunk],      convert_to_numpy=True)[0]
        retrieved_embs = self.embed.encode(retrieved_chunks,   convert_to_numpy=True)

        relevant = sum(
            1 for emb in retrieved_embs
            if self._cosine(query_emb, emb) >= relevance_threshold
        )
        return relevant / len(retrieved_chunks)

    # ------------------------------------------------------------------
    # METRIC 3 — Answer Faithfulness (RAGAS-style)
    # Cosine similarity between the answer embedding and the joint
    # embedding of all retrieved context chunks.
    # High = answer is grounded in retrieved context (faithful).
    # Low  = answer diverges from context (potential hallucination).
    # ------------------------------------------------------------------
    def answer_faithfulness(
        self,
        answer: str,
        context_chunks: List[str],
    ) -> float:
        if not answer or not context_chunks:
            return 0.0

        answer_emb   = self.embed.encode([answer],                    convert_to_numpy=True)[0]
        context_text = " ".join(context_chunks)
        context_emb  = self.embed.encode([context_text],              convert_to_numpy=True)[0]

        return self._cosine(answer_emb, context_emb)

    # ------------------------------------------------------------------
    # METRIC 4 — Context Recall
    # Sentence-level: fraction of chunk sentences whose semantic content
    # is present (cosine sim >= recall_threshold) in the answer.
    # With overlap: duplicate sentences at boundaries may inflate this
    # metric slightly — this is expected and worth noting in your study.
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
        self.chunks:     List[str]           = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        print("✅ RAG Retriever initialized")

    def build_index(self, chunks: List[str]):
        print(f"\n📚 Building FAISS index from {len(chunks)} chunks...")
        self.chunks = chunks
        self.embeddings = self.embedding_model.encode(
            chunks, show_progress_bar=True, convert_to_numpy=True
        )
        dimension   = self.embeddings.shape[1]
        self.index  = faiss.IndexFlatL2(dimension)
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
        Retrieve top_k chunks while enforcing diversity.
        With overlap in the index, adjacent chunks are very similar, so
        diversity filtering here is especially important to avoid returning
        near-duplicate overlapping neighbours.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        query_emb          = self.embedding_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, top_k * 3)  # wider candidate pool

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
    difficulty:    str = "medium",
    num_questions: int = 1,
    max_length:    int = 1024,
    temperature:   float = 0.7,
) -> Tuple[str, List[str], float]:
    """Returns (mcq_text, retrieved_chunks, retrieval_latency_ms)."""

    t0 = time.time()
    # Wider candidate pool passed to retrieve_diverse to handle the
    # higher chunk count that comes with overlap
    related_chunks        = retriever.retrieve_diverse(chunk, top_k=3, diversity_threshold=0.6)
    retrieval_latency_ms  = (time.time() - t0) * 1000

    prompt = create_rag_enhanced_prompt(
        main_content=chunk[:1500],
        related_contexts=related_chunks,
        difficulty=difficulty,
        num_questions=num_questions,
    )

    inputs = tokenizer(
        prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048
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

        options = {}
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
            r'Explanation:\s*(.+?)(?=\n\nQuestion:|\n---|\Z)', block,
            re.DOTALL | re.IGNORECASE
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
    print("📊 EVALUATION METRICS REPORT — Fixed Chunking (With Overlap)")
    print("="*70)
    print(f"  Chunking Strategy          : {pipeline_metrics.chunking_strategy}")
    print(f"  Chunk Size (chars)         : {pipeline_metrics.chunk_size}")
    print(f"  Overlap (chars)            : {pipeline_metrics.overlap}")
    print(f"  Total Chunks               : {pipeline_metrics.total_chunks}")
    print(f"  Questions Generated        : {pipeline_metrics.total_questions_generated}")
    print(f"  Questions Valid            : {pipeline_metrics.total_questions_valid}")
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
    print("  ── Overlap Impact Note ────────────────────────────────────────────")
    overlap_pct = (pipeline_metrics.overlap / pipeline_metrics.chunk_size) * 100
    extra_chunks = pipeline_metrics.total_chunks
    print(f"  Overlap is {overlap_pct:.0f}% of chunk size → more chunks in index,")
    print(f"  better boundary coverage but higher memory + latency.")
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

def generate_mcqs_fixed_with_overlap(
    model,
    tokenizer,
    pdf_path:            str,
    difficulty:          str           = "medium",
    questions_per_chunk: int           = 2,
    chunk_size:          int           = 2000,
    overlap:             int           = 200,
    max_chunks:          Optional[int] = None,
    mcq_output_file:     Optional[str] = None,
    metrics_output_file: Optional[str] = None,
) -> Tuple[List[Dict], PipelineMetrics]:
    """
    End-to-end pipeline:
      1. Extract PDF text
      2. Fixed-size chunking WITH overlap
      3. Build FAISS index for RAG (more vectors than no-overlap version)
      4. For each chunk: generate MCQs + compute 4 metrics
      5. Save MCQs and metrics report

    Key difference from no-overlap version:
      - `overlap` chars are repeated between adjacent chunks
      - FAISS index is larger (more chunks) → better retrieval coverage
      - diversity_threshold in retrieve_diverse is critical to avoid
        returning near-duplicate overlapping neighbours
      - Total chunks will be more than no-overlap for the same document

    Returns:
        (all_valid_questions, pipeline_metrics)
    """
    print("\n" + "="*70)
    print("🚀 Fixed Chunking (With Overlap) — RAG MCQ Pipeline with Metrics")
    print(f"   chunk_size={chunk_size}  overlap={overlap}  "
          f"overlap_ratio={overlap/chunk_size*100:.0f}%")
    print("="*70)

    # ── Shared embedding model ──────────────────────────────────────────────
    print(f"\n🔗 Loading shared embedding model: {EMBEDDING_MODEL_NAME}")
    shared_embed = SentenceTransformer(EMBEDDING_MODEL_NAME)
    metrics_calc = MetricsCalculator(shared_embed)

    # ── PDF extraction ──────────────────────────────────────────────────────
    pdf_text = extract_text_from_pdf(pdf_path)
    if not pdf_text:
        print("❌ Failed to extract text from PDF.")
        return [], PipelineMetrics()

    # ── Chunking — WITH OVERLAP ─────────────────────────────────────────────
    print(f"\n✂️  Chunking text (fixed size={chunk_size}, overlap={overlap})...")
    chunks = chunk_text_fixed_with_overlap(pdf_text, chunk_size=chunk_size, overlap=overlap)
    print(f"✅ Created {len(chunks)} overlapping chunks")

    # ── RAG index ───────────────────────────────────────────────────────────
    retriever = RAGRetriever(shared_embed)
    retriever.build_index(chunks)

    # ── Limit chunks ────────────────────────────────────────────────────────
    if max_chunks:
        chunks = chunks[:max_chunks]
    print(f"📊 Processing {len(chunks)} chunk(s)")

    # ── Pipeline metrics object ─────────────────────────────────────────────
    pipeline_metrics = PipelineMetrics(
        chunking_strategy="fixed_with_overlap",
        chunk_size=chunk_size,
        overlap=overlap,
        total_chunks=len(chunks),
    )

    all_questions: List[Dict] = []
    total_parsed = 0

    # ── Per-chunk loop ───────────────────────────────────────────────────────
    for i, chunk in enumerate(chunks, 1):
        print(f"\n{'='*70}")
        print(f"🔄 Processing Chunk {i}/{len(chunks)}")
        print(f"{'='*70}")

        # ── METRIC 1: Chunk Semantic Coherence ────────────────────────────
        coherence = metrics_calc.chunk_semantic_coherence(chunk)
        print(f"  📐 Semantic Coherence : {coherence:.4f}")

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
            raw_questions = parse_mcqs(mcq_text)
            total_parsed += len(raw_questions)
            valid_questions = clean_and_validate_mcqs(raw_questions)
            all_questions.extend(valid_questions)

            # Composite answer text used for faithfulness + recall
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
            overlap_chars=overlap,
            semantic_coherence_score=coherence,
            retrieval_precision_at_k=precision_at_k,
            answer_faithfulness_score=faithfulness,
            context_recall_score=recall,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
        )
        pipeline_metrics.per_chunk_metrics.append(asdict(chunk_metrics))

    # ── Finalise pipeline metrics ────────────────────────────────────────────
    pipeline_metrics.total_questions_generated = total_parsed
    pipeline_metrics.total_questions_valid     = len(all_questions)
    pipeline_metrics.update_averages()

    # ── Display results ──────────────────────────────────────────────────────
    display_mcqs(all_questions)
    print_metrics_report(pipeline_metrics)

    # ── Save outputs ─────────────────────────────────────────────────────────
    pdf_stem     = Path(pdf_path).stem
    mcq_file     = mcq_output_file     or f"{pdf_stem}_mcqs_fixed_overlap.json"
    metrics_file = metrics_output_file or f"{pdf_stem}_metrics_fixed_overlap.json"
    save_outputs(all_questions, pipeline_metrics, mcq_file, metrics_file)

    print(f"\n✨ Done! {len(all_questions)} valid MCQs generated with 4 metrics tracked.")
    return all_questions, pipeline_metrics


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    model, tokenizer = load_model()

    pdf_path = "chunking_test_document.pdf"   # ← replace with your PDF

    questions, metrics = generate_mcqs_fixed_with_overlap(
        model=model,
        tokenizer=tokenizer,
        pdf_path=pdf_path,
        difficulty="medium",
        questions_per_chunk=2,
        chunk_size=2000,
        overlap=200,             # ← 10% overlap (change to 400 for 20%, 600 for 30%)
        max_chunks=None,         # None = process all chunks
    )

    print(f"\n🎉 Pipeline complete — {len(questions)} MCQs, metrics saved.")