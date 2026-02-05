
import sys
import os
import unittest
from unittest.mock import MagicMock

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.orchestrator import Orchestrator

class TestPipeline(unittest.TestCase):
    def setUp(self):
        # Mock agents to avoid API calls and model loading during quick tests
        self.orchestrator = Orchestrator()
        self.orchestrator.vision.detect = MagicMock(return_value={
            "image_path": "test.jpg",
            "annotated_path": "output/test/annotated.jpg",
            "detection_count": 1,
            "detections": [{"label": "person", "confidence": 0.9, "bbox": [0,0,10,10], "crop_path": "crop.jpg"}]
        })
        self.orchestrator.scene.analyze_scene = MagicMock(return_value={
            "scene_type": "Construction",
            "environment_context": "Daytime",
            "key_observations": "Workers present"
        })
        self.orchestrator.retrieval.retrieve_rules = MagicMock(return_value=[
             {"category": "Safety", "rule": "Wear hard hat", "risk_level": "High"}
        ])
        self.orchestrator.risk.assess_risk = MagicMock(return_value={
            "risks": [{"hazard": "No hard hat", "severity": "High", "description": "Worker without PPE"}],
            "anomalies": [],
            "safety_score": 40
        })

    def test_pipeline_flow(self):
        print("Testing Pipeline Flow...")
        # Create dummy file
        with open("test.jpg", "w") as f:
            f.write("dummy")
            
        pipeline = self.orchestrator.run_pipeline("test.jpg")
        
        steps = []
        for update in pipeline:
            steps.append(update.get("step"))
            if "error" in update:
                 self.fail(f"Pipeline error: {update['error']}")
                 
        self.assertIn("vision_complete", steps)
        self.assertIn("scene_complete", steps)
        self.assertIn("retrieval_complete", steps)
        self.assertIn("risk_complete", steps)
        self.assertIn("fusion_complete", steps)
        self.assertIn("complete", steps)
        
        print("Pipeline Flow Verified.")
        
        # Cleanup
        os.remove("test.jpg")

if __name__ == "__main__":
    unittest.main()
