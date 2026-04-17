from pathlib import Path
import logging
from typing import Optional

from app.ingestion.loaders.loader_factory import LoaderFactory
from app.ingestion.chunking.chunker import Chunker
from app.src.embedder import Embedder
from app.src.index_writer import IndexWriter

logger = logging.getLogger(__name__)

class IngestionService:
    def __init__(self, index_base_dir: Path):
        self.chunker = Chunker()
        self.embedder = Embedder()
        self.index_writer = IndexWriter(base_dir=index_base_dir)

    def ingest(
        self,
        document_path: Path,      
        chunking_strategy: str,
        index_type: str,
        token_limit: int = 512,
        max_chars: int = 500      
    ) -> None:
        """
        Loads, chunks, embeds, and indexes a document.
        Includes robust metadata enrichment to ensure accurate citations in the RAG pipeline.
        """
        logger.info("Ingesting %s into '%s'", document_path.name, index_type)

        # 1. Load the document blocks
        loader = LoaderFactory.get_loader(document_path)
        blocks = loader.load(document_path)
        if not blocks: 
            logger.warning("No blocks loaded from document: %s", document_path.name)
            return

        # 2. Convert blocks to chunks based on strategy
        chunks = self.chunker.chunk(
            blocks=blocks,
            strategy=chunking_strategy,
            token_limit=token_limit,
            max_chars=max_chars     
        )
        if not chunks: 
            logger.warning("Chunking resulted in zero chunks for: %s", document_path.name)
            return

        # 3. Metadata Enrichment (Critical for Citations)
        # We standardize various metadata keys used by different loaders (PDF, PPTX, etc.)
        for chunk in chunks:
            # Consistently track filename
            chunk["filename"] = document_path.name
            
            # Extract page information from potential metadata sources
            # Some loaders use 'page', some 'page_label', some 'slide'
            meta = chunk.get("metadata", {})
            page_val = (
                chunk.get("page_number") or 
                meta.get("page_number") or 
                meta.get("page") or 
                meta.get("page_label") or 
                meta.get("slide")
            )
            
            # Store standardized page_number (defaults to 1 if not found)
            chunk["page_number"] = page_val if page_val is not None else 1
            
            # Ensure the nested metadata dict is fully populated for the IndexWriter
            if "metadata" not in chunk:
                chunk["metadata"] = {}
            
            chunk["metadata"]["page_number"] = chunk["page_number"]
            chunk["metadata"]["filename"] = chunk["filename"]

        # 4. Generate Embeddings
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed(texts)

        # 5. Write to FAISS Index
        self.index_writer.write(
            chunks=chunks,
            embeddings=embeddings,
            index_name=index_type
        )
        
        logger.info("Successfully completed ingestion for %s. Total chunks: %d", 
                    document_path.name, len(chunks))