
import google.generativeai as genai
import textwrap
import json
import os
import sys
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.llm_client import llm_client

class SceneAgent:
    def __init__(self):
        print("Initializing Scene Agent (Gemini)...")
        # Directive 3: Centralize the LLM Client
        self.model = llm_client

    def analyze_scene(self, image_path: str, detections: list):
        """
        Uses Gemini to analyze the scene context, given the image and YOLO detections.
        """
        print(f"Scene Agent analyzing: {image_path}")
        img = Image.open(image_path)
        
        detection_str = ", ".join([d['label'] for d in detections])
        
        prompt = f"""
        You are an expert aerial/outdoor scene analyst. 
        Analyze this image. 
        
        I have already detected the following objects using YOLO: {detection_str}.
        
        Please provide a structured analysis:
        1. **Scene Type**: (e.g., Urban, Construction, Rural, Highway, Nature)
        2. **Environment Context**: Describe the weather, time of day, and surface conditions (e.g., paved road, muddy ground).
        3. **Key Observations**: What is happening? Are there any potential hazards visible that object detection might miss (e.g., complex interactions, dangerous proximity)?
        
        Return your response in JSON format with keys: 'scene_type', 'environment_context', 'key_observations'.
        """
        
        try:
            response = self.model.generate_content([prompt, img])
            # Basic cleanup if markdown backticks are present
            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except Exception as e:
            print(f"Error in Scene Agent: {e}")
            return {
                "scene_type": "Unknown",
                "environment_context": "Error analyzing scene",
                "key_observations": f"Analysis failed: {str(e)}"
            }

if __name__ == "__main__":
    pass
