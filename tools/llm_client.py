
import google.generativeai as genai
from google.api_core import exceptions
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import os
import sys

# Add parent dir to path to find config
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from config import config

class LLMClient:
    def __init__(self):
        if not config.GEMINI_API_KEY:
             raise ValueError("GEMINI_API_KEY not set")
        genai.configure(api_key=config.GEMINI_API_KEY)
        
        # Directive 1: Enforce Model Version gemini-2.5-flash-lite
        # Fallback Plan: if this fails with Quota error, try "gemini-1.5-pro" (slow, 2 RPM)
        self.model_name = "gemini-2.5-flash-lite" 
        self.model = genai.GenerativeModel(self.model_name)
        print(f"LLM Client Initialized with model: {self.model_name}")

    # Directive 2: Implement "Indestructible" Retry Logic
    @retry(
        retry=retry_if_exception_type(exceptions.ResourceExhausted),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        stop=stop_after_attempt(10),
        reraise=True
    )
    def generate_content(self, contents, generation_config=None):
        """
        Wrapper for model.generate_content with robust retry logic.
        """
        return self.model.generate_content(contents, generation_config=generation_config)

# Singleton instance
llm_client = LLMClient()
