
from sentence_transformers import SentenceTransformer

from knowledge_agent.rag.text_chunker import TextChunk

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class EmbeddingService:
    """Génère des embeddings pour les textes et les segments documentaires."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        if not model_name.strip():
            raise ValueError("model_name cannot be empty.")

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Transforme une liste de textes en vecteurs numériques."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("texts cannot contain empty strings.")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings.tolist()

    def embed_chunks(self, chunks: list[TextChunk]) -> list[list[float]]:
        """Génère un embedding pour chaque segment documentaire."""

        texts = [chunk.text for chunk in chunks]

        return self.encode(texts)
