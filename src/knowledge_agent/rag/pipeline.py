
from pathlib import Path

from knowledge_agent.config import CHROMA_DIR
from knowledge_agent.rag.document_loader import load_pdf
from knowledge_agent.rag.embeddings import EmbeddingService
from knowledge_agent.rag.text_chunker import chunk_pages
from knowledge_agent.rag.vector_store import VectorStore


class RAGPipeline:
    """Orchestre les différentes étapes du pipeline RAG."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService()
        )

        self.vector_store = (
            vector_store
            if vector_store is not None
            else VectorStore(persist_directory=str(CHROMA_DIR))
        )

    def index_pdf(
        self,
        file_path: str | Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> int:
        """Charge, découpe et indexe un document PDF."""

        pages = load_pdf(file_path)

        chunks = chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if not chunks:
            return 0

        embeddings = self.embedding_service.embed_chunks(chunks)

        self.vector_store.add_chunks(chunks, embeddings)

        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict:
        """Recherche les passages les plus pertinents pour une question."""

        if not query.strip():
            raise ValueError("query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_service.encode([query])[0]

        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )
