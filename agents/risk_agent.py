
import google.generativeai as genai
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.llm_client import llm_client

class RiskAgent:
    def __init__(self):
        print("Initializing Risk Agent (Gemini)...")
        # Directive 3: Centralize the LLM Client
        self.model = llm_client

    def assess_risk(self, detections: list, scene_analysis: dict, retrieved_rules: list):
        """
        Synthesize inputs to identify risks and anomalies.
        """
        print("Risk Agent assessing situation...")
        
        rules_text = "\n".join([f"- [{r['category']} - {r['risk_level']}] {r['rule']}" for r in retrieved_rules])
        detection_text = json.dumps(detections, indent=2)
        scene_text = json.dumps(scene_analysis, indent=2)
        
        prompt = f"""
        You are an AI Risk Assessment Specialist for aerial operations.
        
        **Input Data:**
        1. **Detections**: {detection_text}
        2. **Scene Analysis**: {scene_text}
        3. **Safety Rules Ref**: 
        {rules_text}
        
        **Task:**
        Analyze the situation for safety hazards, rule violations, and anomalies.
        
        **Scoring Guidelines:**
        - Start at 100.
        - Deduct points for every hazard/risk identified based on severity (Critical: -40, High: -20, Medium: -10, Low: -5).
        - If "Safe Operation" or "Clear Airspace" rules are retrieved and match the scene, ensure the score remains high.
        - If NO hazards are found, the score should be 90-100.
        
        **Output JSON Format:**
        {{
            "risks": [
                {{
                    "hazard": "Name of hazard",
                    "severity": "Low/Medium/High/Critical",
                    "description": "Explanation of why this is a risk",
                    "rule_ref": "ID or text of rule if applicable"
                }}
            ],
            "anomalies": [
                "List of any strange or anomalous conditions detected"
            ],
            "safety_score": 0-100 (100 is perfectly safe)
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            text = response.text.replace("```json", "").replace("```", "").strip()
            return json.loads(text)
        except Exception as e:
            print(f"Error in Risk Agent: {e}")
            return {"risks": [], "anomalies": ["Error computing risks"], "safety_score": 0}
