
import sys
import os
import json
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agents.vision_agent import VisionAgent
from agents.scene_agent import SceneAgent
from agents.retrieval_agent import RetrievalAgent
from agents.risk_agent import RiskAgent
from agents.fusion_agent import FusionAgent
from agents.decision_agent import DecisionAgent

class Orchestrator:
    def __init__(self):
        print("Initializing Orchestrator...")
        self.vision = VisionAgent()
        self.scene = SceneAgent()
        self.retrieval = RetrievalAgent()
        self.risk = RiskAgent()
        self.fusion = FusionAgent()
        self.decision = DecisionAgent()

    def run_pipeline(self, image_path: str):
        """
        Executes the full agentic pipeline.
        Yields intermediate results for UI progress updates.
        """
        if not os.path.exists(image_path):
            yield {"error": f"Image not found: {image_path}"}
            return

        pipeline_log = []

        # 1. Vision
        yield {"status": "Running Vision Agent...", "step": "vision"}
        try:
            detections_summary = self.vision.detect(image_path)
            pipeline_log.append("Vision Agent: Completed")
            yield {"step": "vision_complete", "data": detections_summary}
        except Exception as e:
            yield {"error": f"Vision Agent Failed: {e}"}
            return

        # 2. Scene
        yield {"status": "Running Scene Agent...", "step": "scene"}
        try:
            scene_analysis = self.scene.analyze_scene(image_path, detections_summary["detections"])
            pipeline_log.append("Scene Agent: Completed")
            yield {"step": "scene_complete", "data": scene_analysis}
        except Exception as e:
             yield {"error": f"Scene Agent Failed: {e}"}
             return

        # 3. Retrieval
        yield {"status": "Retrieving Knowledge...", "step": "retrieval"}
        try:
            # Extract keywords from detections and scene
            keywords = [d['label'] for d in detections_summary["detections"]]
            keywords.append(scene_analysis.get("scene_type", ""))
            
            # De-duplicate and clean
            keywords = list(set([k for k in keywords if k]))
            
            retrieved_rules = self.retrieval.retrieve_rules(keywords)
            pipeline_log.append(f"Retrieval Agent: Fetched {len(retrieved_rules)} rules")
            yield {"step": "retrieval_complete", "data": retrieved_rules}
        except Exception as e:
            yield {"error": f"Retrieval Agent Failed: {e}"}
            return

        # 4. Risk Reasoning
        yield {"status": "Assessing Risks...", "step": "risk"}
        try:
            risk_assessment = self.risk.assess_risk(
                detections_summary["detections"], 
                scene_analysis, 
                retrieved_rules
            )
            pipeline_log.append("Risk Agent: Completed")
            yield {"step": "risk_complete", "data": risk_assessment}
        except Exception as e:
            yield {"error": f"Risk Agent Failed: {e}"}
            return

        # 5. Fusion
        yield {"status": "Fusing Data...", "step": "fusion"}
        fused_state = self.fusion.fuse_data(
            detections_summary["detections"],
            scene_analysis,
            risk_assessment
        )
        yield {"step": "fusion_complete", "data": fused_state}

        # 6. Decision
        yield {"status": "Generating Report...", "step": "decision"}
        final_decision = self.decision.make_decision(fused_state)
        
        yield {"step": "complete", "data": final_decision, "log": pipeline_log}

if __name__ == "__main__":
    # Test run
    pass
