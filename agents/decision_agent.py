
import json
import textwrap

class DecisionAgent:
    def __init__(self):
        print("Initializing Decision Agent...")

    def make_decision(self, fused_state: dict):
        """
        Generates the final decision report and recommendations.
        """
        print("Decision Agent generating report...")
        
        score = fused_state["summary"]["safety_score"]
        risks = fused_state["details"]["risk_analysis"].get("risks", [])
        
        # Rule-based decision logic
        if score >= 90:
            action = "PROCEED"
            label = "EXCELLENT / SAFE"
            recommendation = "Conditions are optimal. Continue with standard flight plan."
        elif score >= 75:
            action = "PROCEED"
            label = "GOOD / STABLE"
            recommendation = "Operation appears safe. Continue with standard monitoring."
        elif score >= 50:
            action = "CAUTION"
            label = "MODERATE RISK"
            recommendation = "Proceed with caution. Address identified low/medium risks."
        elif score >= 25:
            action = "HALT / INTERVENE"
            label = "HIGH RISK"
            recommendation = "Immediate attention required. Significant hazards detected."
        else:
            action = "EMERGENCY STOP"
            label = "CRITICAL / VERY UNSAFE"
            recommendation = "Do not fly. Environment is extremely hazardous."
            
        # Human Readable Report Construction
        risk_bullets = "\n".join([f"- [{r['severity']}] {r['hazard']}: {r['description']}" for r in risks])
        if not risk_bullets:
            risk_bullets = "- No significant risks identified."
            
        scene_summary = fused_state["details"]["scene"].get("key_observations", "No observations.")
        
        report_text = f"""
        **DECISION REPORT**
        -------------------
        **Action**: {action}
        **Safety Level**: {label}
        **Safety Score**: {score}/100
        
        **Scene Overview**:
        {fused_state['summary']['scene_type']} - {fused_state['details']['scene'].get('environment_context', '')}
        
        **Key Risks**:
        {risk_bullets}
        
        **Recommendation**:
        {recommendation}
        """
        
        final_output = {
            "decision": action,
            "safety_level": label,
            "recommendation": recommendation,
            "structured_report": fused_state,
            "human_readable_report": textwrap.dedent(report_text)
        }
        
        return final_output
