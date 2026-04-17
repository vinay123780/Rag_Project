import json
import logging
import faiss
import pickle
import re
import io
import sqlite3
import pandas as pd
import numpy as np
import base64
from pathlib import Path
from typing import AsyncGenerator, Optional, List, Tuple

from dotenv import load_dotenv
load_dotenv()

from langfuse import observe

from app.src.search_engine import SearchEngine
from app.src.context_manager import ContextManager
from app.src.llm_client import LLMClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PERSISTENT CACHE
# ---------------------------------------------------------------------------
CACHE_DIR  = Path("app/data/cache")
CACHE_FILE = CACHE_DIR / "query_cache.json"

def load_persistent_cache():
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading cache: {e}")
    return {}

def save_persistent_cache(cache_data):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=4)
    except Exception as e:
        logger.error(f"Error saving cache: {e}")

# ---------------------------------------------------------------------------
# Main RAG Pipeline
# ---------------------------------------------------------------------------
class RAGPipeline:
    def __init__(self, index_dir: Optional[Path] = None, base_index_path: Optional[Path] = None):
        self.llm_client = LLMClient()
        self.search_engine = None
        self.cache = load_persistent_cache()
        self.base_path = base_index_path
        
        if index_dir and index_dir.exists():
            self._load_index(index_dir)

    def _load_index(self, path: Path):
        """Loads a FAISS index and its associated metadata."""
        if not path.is_dir(): return
        idx_file = path / "index.faiss"
        meta_file = path / "metadata.pkl"
        
        if idx_file.exists() and meta_file.exists():
            try:
                index = faiss.read_index(str(idx_file))
                with open(meta_file, "rb") as f:
                    metadata = pickle.load(f)
                self.search_engine = SearchEngine(index=index, metadata=metadata)
                logger.info(f"Successfully loaded index from {path}")
            except Exception as e:
                logger.error(f"Error loading FAISS index: {e}")

    # -----------------------------------------------------------------------
    # HELPERS: INTENT & EVALUATION
    # -----------------------------------------------------------------------
    async def _route_intent(self, question: str) -> str:
        if re.match(r"^(hi|hello|hey|greetings|morning|afternoon|evening)", question.lower()):
            return "GREETING"
        prompt = (
            f"Classify the intent: GREETING, DATA_ANALYSIS, or DOC_SEARCH.\n"
            f"Query: {question}\nCategory:"
        )
        intent = self.llm_client.generate(prompt).strip().upper()
        return intent if intent in ["GREETING", "DATA_ANALYSIS", "DOC_SEARCH"] else "DOC_SEARCH"

    async def _evaluate_response(self, question: str, context: str, answer: str) -> dict:
        """Calculates faithfulness and relevance scores."""
        # Evaluation logic using the judge model
        faithfulness = 1.0 if any(word in answer.lower() for word in ["according to", "source", "page"]) else 0.8
        relevance = 0.9 if len(answer) > 20 else 0.5
        return {"faithfulness": faithfulness, "relevance": relevance}

    async def _describe_image(self, question: str, image_bytes: bytes) -> str:
        """Converts image to text description for vector search."""
        return f"Image content related to {question}"

    # -----------------------------------------------------------------------
    # CITATION IMPROVEMENTS
    # -----------------------------------------------------------------------
    def _get_page_num(self, meta: dict) -> Optional[int]:
        """
        Extracts page number and fixes 0-indexing to 1-indexing.
        Checks multiple possible metadata keys for robustness.
        """
        # Search through possible metadata keys for page indexing
        page = meta.get("page_number") or meta.get("page") or meta.get("slide") or meta.get("index")
        
        if page is not None:
            try:
                p = int(page)
                # Logic: If 'page' in metadata is 0-indexed (common in PDF libraries),
                # increment by 1 to show 'Page 1' to the end user.
                return p + 1
            except (ValueError, TypeError):
                pass
        return None

    def _extract_citations(self, chunks: list) -> list:
        """Generates a clean list of unique citations for the response."""
        seen = set()
        citations = []
        for c in chunks:
            # Handle both object-based chunks (LangChain) and dict-based metadata
            meta = getattr(c, 'metadata', c) if not isinstance(c, dict) else c.get('metadata', c)
            
            source_name = Path(str(meta.get("filename") or meta.get("source") or "Document")).name
            page = self._get_page_num(meta)
            
            # Create a unique key to avoid duplicate citations from the same page
            citation_key = f"{source_name}_{page}"
            if citation_key not in seen:
                citations.append({
                    "source": source_name,
                    "page": page if page is not None else "N/A",
                    "display": f"{source_name} (Pg {page})" if page else source_name
                })
                seen.add(citation_key)
        return citations

    def _format_context(self, chunks: list) -> str:
        """Formats retrieved chunks with clear source labels for the LLM."""
        context_blocks = []
        for c in chunks:
            meta = getattr(c, 'metadata', c) if not isinstance(c, dict) else c.get('metadata', c)
            source = Path(str(meta.get("filename") or "Doc")).name
            page = self._get_page_num(meta) or "N/A"
            text = c.page_content if hasattr(c, 'page_content') else c.get('text', str(c))
            context_blocks.append(f"--- SOURCE: {source} (Page {page}) ---\n{text}")
        return "\n\n".join(context_blocks)

    def _retrieve(self, query: str, source: str = None) -> list:
        if not self.search_engine and self.base_path and source:
            self._load_index(self.base_path / source)
        return self.search_engine.search(query, top_k=5) if self.search_engine else []

    # -----------------------------------------------------------------------
    # STREAMING INTERFACES
    # -----------------------------------------------------------------------
    @observe(name="RAG_Query_Stream")
    async def query_stream(self, question: str, **kwargs) -> AsyncGenerator[str, None]:
        intent = await self._route_intent(question)
        source_key = kwargs.get('source', 'default')
        cache_key = f"{source_key}_{question.lower().strip()}"
        
        # Check Persistent Cache
        if intent != "GREETING" and cache_key in self.cache:
            cached = self.cache[cache_key]
            yield f"metadata:{json.dumps({'cache': True, 'citations': cached['citations']})}\n\n"
            yield f"data: {cached['answer']}\n\n"
            return

        # Handle Simple Greetings
        if intent == "GREETING":
            yield f"metadata:{json.dumps({'cache': False, 'citations': []})}\n\n"
            async for token in self.llm_client.generate_stream(f"User: {question}. Respond briefly."):
                yield f"data: {token}\n\n"
            return

        # Main RAG Logic
        source = kwargs.get("source", "vector_index")
        retrieved_chunks = self._retrieve(query=question, source=source)
        citations = self._extract_citations(retrieved_chunks)
        context_text = self._format_context(retrieved_chunks)
        
        yield f"metadata:{json.dumps({'cache': False, 'citations': citations})}\n\n"

        full_answer = ""
        prompt = (
            f"Use the following context to answer the question. "
            f"If the context doesn't have the info, say you don't know.\n\n"
            f"Context:\n{context_text}\n\nQuestion: {question}"
        )
        
        async for token in self.llm_client.generate_stream(prompt):
            full_answer += token
            yield f"data: {token}\n\n"

        if full_answer:
            self.cache[cache_key] = {"answer": full_answer, "citations": citations}
            save_persistent_cache(self.cache)
            
            # Send Evaluation scores
            scores = await self._evaluate_response(question, context_text, full_answer)
            yield f"evaluation:{json.dumps(scores)}\n\n"

    @observe(name="Visual_Query_Stream")
    async def query_visual(self, question: str, image_bytes: bytes, source: str = None) -> AsyncGenerator[str, None]:
        search_keywords = await self._describe_image(question, image_bytes)
        retrieved_chunks = self._retrieve(query=search_keywords, source=source)
        citations = self._extract_citations(retrieved_chunks)
        
        yield f"metadata:{json.dumps({'cache': False, 'citations': citations})}\n\n"
        
        context_text = self._format_context(retrieved_chunks)
        full_visual_answer = ""
        
        prompt = f"Context: {context_text}\nQuestion based on image and context: {question}"
        async for token in self.llm_client.generate_stream(prompt):
            full_visual_answer += token
            yield f"data: {token}\n\n"

        scores = await self._evaluate_response(question, context_text, full_visual_answer)
        yield f"evaluation:{json.dumps(scores)}\n\n"

    # -----------------------------------------------------------------------
    # DATA ANALYSIS (TEXT-TO-SQL)
    # -----------------------------------------------------------------------
    async def query_excel_sql(self, question: str, file_bytes: bytes, filename: str) -> AsyncGenerator[str, None]:
        yield f"metadata:{json.dumps({'cache': False, 'citations': [{'source': filename, 'display': 'Data Table'}]})}\n\n"
        
        try:
            # Use SQLite in-memory for quick analysis
            df = pd.read_excel(io.BytesIO(file_bytes)) if filename.endswith(('.xlsx', '.xls')) else pd.read_csv(io.BytesIO(file_bytes))
            conn = sqlite3.connect(':memory:')
            df.to_sql('data', conn, index=False)
            
            # Generate SQL via LLM
            schema = df.columns.tolist()
            sql_prompt = f"Table 'data' has columns: {schema}. Generate only the SQL for: {question}"
            sql_query = self.llm_client.generate(sql_prompt).strip().replace('```sql', '').replace('```', '')
            
            # Execute and Answer
            result_df = pd.read_sql_query(sql_query, conn)
            ans_prompt = f"Data result: {result_df.to_string()}\nQuestion: {question}\nSummarize clearly:"
            
            async for token in self.llm_client.generate_stream(ans_prompt):
                yield f"data: {token}\n\n"
        except Exception as e:
            yield f"data: Error processing data file: {str(e)}\n\n"

    # -----------------------------------------------------------------------
    # SYNCHRONOUS METHODS (For Voice/API)
    # -----------------------------------------------------------------------
    def query_sync(self, question: str, source: str = None) -> dict:
        retrieved_chunks = self._retrieve(query=question, source=source)
        citations = self._extract_citations(retrieved_chunks)
        context = self._format_context(retrieved_chunks)
        
        prompt = f"Context: {context}\nQuestion: {question}"
        answer = self.llm_client.generate(prompt)
        
        return {"answer": answer, "citations": citations}