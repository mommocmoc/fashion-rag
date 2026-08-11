import os
from typing import List, Union
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

class GeminiEmbedder:
    """
    Wrapper for Gemini Multimodal & Text Embeddings using google-genai SDK.
    Supports text embedding and image embedding.
    Includes mock fallback mode for development without API key.
    """
    def __init__(self, api_key: str = None, dimension: int = 768):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.dimension = dimension
        self.client = None
        
        if self.api_key:
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                print("✨ Gemini GenAI Client initialized successfully.")
            except Exception as e:
                print(f"⚠️ Failed to initialize Gemini GenAI Client: {e}. Using mock embedder.")
        else:
            print("⚠️ No GEMINI_API_KEY found. Running in mock embedding mode for offline testing.")

    def embed_text(self, text: str) -> List[float]:
        """
        Generate embedding vector for text query or item metadata description using Gemini Embedding 2.
        """
        if not text:
            text = "fashion item"
            
        if self.client:
            try:
                from google.genai import types
                response = self.client.models.embed_content(
                    model="models/gemini-embedding-2",
                    contents=text,
                    config=types.EmbedContentConfig(output_dimensionality=self.dimension)
                )
                if response.embeddings and len(response.embeddings) > 0:
                    return list(response.embeddings[0].values)
            except Exception as e:
                print(f"⚠️ Text embedding API error: {e}. Using mock vector.")
                
        # Mock vector fallback
        return self._generate_mock_vector(text)

    def embed_image(self, image_input: Union[str, Image.Image]) -> List[float]:
        """
        Generate embedding vector for an image file path or PIL Image instance using Gemini Embedding 2.
        """
        if self.client:
            try:
                from google.genai import types
                if isinstance(image_input, str):
                    image = Image.open(image_input)
                else:
                    image = image_input
                
                response = self.client.models.embed_content(
                    model="models/gemini-embedding-2",
                    contents=image,
                    config=types.EmbedContentConfig(output_dimensionality=self.dimension)
                )
                if response.embeddings and len(response.embeddings) > 0:
                    return list(response.embeddings[0].values)
            except Exception as e:
                print(f"⚠️ Image embedding API error: {e}. Using mock vector.")
                
        key = str(image_input) if isinstance(image_input, str) else "pil_image"
        return self._generate_mock_vector(key)

    def embed_image_text(self, text: str, image_input: Union[str, Image.Image]) -> List[float]:
        """
        Generate joint multimodal embedding vector by sending both Image & Text content to Gemini Embedding 2.
        """
        if self.client:
            try:
                from google.genai import types
                if isinstance(image_input, str) and os.path.exists(image_input):
                    image = Image.open(image_input)
                elif isinstance(image_input, Image.Image):
                    image = image_input
                else:
                    image = None
                
                contents = []
                if image:
                    contents.append(image)
                if text:
                    contents.append(text)
                    
                if not contents:
                    contents = ["fashion item"]
                    
                response = self.client.models.embed_content(
                    model="models/gemini-embedding-2",
                    contents=contents,
                    config=types.EmbedContentConfig(output_dimensionality=self.dimension)
                )
                if response.embeddings and len(response.embeddings) > 0:
                    return list(response.embeddings[0].values)
            except Exception as e:
                print(f"⚠️ Joint Image+Text embedding API error: {e}. Using mock vector.")
                
        key = f"{text}_{str(image_input)}"
        return self._generate_mock_vector(key)


    def _generate_mock_vector(self, seed_text: str) -> List[float]:
        """Generate deterministic pseudo-random 768-dim vector for testing without API key."""
        import random
        rnd = random.Random(hash(seed_text) & 0xffffffff)
        vec = [rnd.uniform(-1.0, 1.0) for _ in range(self.dimension)]
        # Normalize
        norm = sum(x**2 for x in vec) ** 0.5
        return [x / norm for x in vec]
