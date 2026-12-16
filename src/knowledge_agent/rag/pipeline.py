
from pathlib import Path

from knowledge_agent.config import CHROMA_DIR
from knowledge_agent.rag.answer_generator import (
    AnswerGenerator,
    RetrievedPassage,
)
from knowledge_agent.rag.document_loader import load_pdf
from knowledge_agent.rag.embeddings import EmbeddingService
from knowledge_agent.rag.text_chunker import chunk_pages
from knowledge_agent.rag.vector_store import VectorStore

MAX_COSINE_DISTANCE = 0.6


class RAGPipeline:
    """Orchestre les différentes étapes du pipeline RAG."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        answer_generator: AnswerGenerator | None = None,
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

        self.answer_generator = (
            answer_generator
            if answer_generator is not None
            else AnswerGenerator()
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
        """Recherche les passages pertinents et écarte les résultats trop éloignés."""

        if not query.strip():
            raise ValueError("query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_service.encode([query])[0]

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )
        distances = results.get("distances")

        if not distances or not distances[0]:
            return results

        relevant_indexes = [
            index
            for index, distance in enumerate(distances[0])
            if distance <= MAX_COSINE_DISTANCE
        ]

        if len(relevant_indexes) == len(distances[0]):
            return results

        results["ids"][0] = [
            results["ids"][0][index]
            for index in relevant_indexes
        ]
        distances[0] = [
            distances[0][index]
            for index in relevant_indexes
        ]

        documents = results.get("documents")
        if documents is not None and documents[0] is not None:
            documents[0] = [
                documents[0][index]
                for index in relevant_indexes
            ]

        metadatas = results.get("metadatas")
        if metadatas is not None and metadatas[0] is not None:
            metadatas[0] = [
                metadatas[0][index]
                for index in relevant_indexes
            ]

        return results

    def answer(
        self,
        query: str,
        top_k: int = 5,
    ) -> str:
        """Répond à une question à partir des passages retrouvés."""

        results = self.search(query, top_k=top_k)
        documents = results.get("documents")
        metadatas = results.get("metadatas")

        if not documents or not documents[0]:
            passages = []
        else:
            document_texts = documents[0]
            document_metadatas = metadatas[0] if metadatas else []

            if len(document_texts) != len(document_metadatas):
                raise ValueError(
                    "Les métadonnées des passages retrouvés sont incomplètes."
                )

            passages = [
                RetrievedPassage(
                    text=text,
                    source=str(metadata["source"]),
                    page_number=int(metadata["page_number"]),
                )
                for text, metadata in zip(
                    document_texts,
                    document_metadatas,
                    strict=True,
                )
            ]

        return self.answer_generator.generate(query, passages)
