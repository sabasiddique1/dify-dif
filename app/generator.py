import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

class Generator:
    def __init__(self, model="gemini-2.5-flash"):
        print("Model name:", model)
        api_key = os.getenv("GEMINI_API_KEY")
        print("GEMINI key loaded:", bool(api_key))

        if not api_key:
            raise ValueError("GEMINI_API_KEY not found")

        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )
        return response.text