
import json

class FusionAgent:
    def __init__(self):
        print("Initializing Fusion Agent...")

    def fuse_data(self, detections, scene_analysis, risks_data):
        """
        Merges all signals into a cohesive state object.
        Resolves conflicts (e.g. if Vision says 'safe' but Risk Agent says 'critical').
        """
        print("Fusion Agent merging data...")
        
        # Simple logic: If Risk Agent says score < 50, override any 'safe' assumptions.
        # But for now we just structure the data cleanly.
        
        fused_state = {
            "summary": {
                "scene_type": scene_analysis.get("scene_type", "Unknown"),
                "detected_objects": [d['label'] for d in detections],
                "risk_count": len(risks_data.get("risks", [])),
                "safety_score": risks_data.get("safety_score", 0)
            },
            "details": {
                "vision": detections,
                "scene": scene_analysis,
                "risk_analysis": risks_data
            }
        }
        
        return fused_state
