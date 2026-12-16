
import chromadb
from chromadb.api.types import QueryResult

from knowledge_agent.rag.text_chunker import TextChunk


class VectorStore:
    """Gère le stockage et la recherche des segments documentaires."""

    def __init__(
        self,
        collection_name: str = "knowledge_base",
        persist_directory: str = "data/chroma",
    ) -> None:
        if not collection_name.strip():
            raise ValueError("collection_name cannot be empty.")

        if not persist_directory.strip():
            raise ValueError("persist_directory cannot be empty.")

        self.client = chromadb.PersistentClient(path=persist_directory)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Enregistre les segments et leurs embeddings."""

        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        if not chunks:
            return

        ids = [
            f"{chunk.source}:{chunk.page_number}:{chunk.chunk_index}"
            for chunk in chunks
        ]

        self.collection.upsert(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                }
                for chunk in chunks
            ],
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> QueryResult:
        """Recherche les segments les plus proches d'un vecteur."""

        if not query_embedding:
            raise ValueError("query_embedding cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

    def count(self) -> int:
        """Retourne le nombre de segments enregistrés."""

        return self.collection.count()
