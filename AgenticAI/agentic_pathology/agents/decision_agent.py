import numpy as np
import json
from typing import Any, Dict, List, Optional
from datetime import datetime

from agentic_pathology.data.case import Case
from agentic_pathology.agents.base_agent import AgentOutput

class DecisionAgent:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.fusion_method = config.get('fusion_method', 'gating')
        self.meta_model = None # Placeholder for sklearn model

    def run(self, case: Case, primary_pred: Dict[str, Any], agent_outputs: Dict[str, AgentOutput]) -> Dict[str, Any]:
        """
        Synthesize final decision.
        """
        # 1. Gather Inputs
        logits = primary_pred.get('logits')
        if logits is not None and hasattr(logits, 'cpu'):
            logits = logits.cpu().numpy()
            probs = primary_pred.get('probs').cpu().numpy()[0]
        else:
            probs = np.array([0.5, 0.5]) # Default
            
        # 2. Aggregates Flags and Quality
        all_flags = []
        overall_confidence = 1.0
        feature_vector = []
        
        for agent_name, output in agent_outputs.items():
            all_flags.extend([f"{agent_name}:{f}" for f in output.flags])
            overall_confidence *= output.confidence
            
            # Flatten features for potential tabular fusion
            for k, v in output.features.items():
                feature_vector.append(float(v))
                
        # 3. Fusion Logic
        final_probs = probs.copy()
        uncertainty = 0.0
        
        if self.fusion_method == 'gating':
            # Rule-based gating
            if 'stain_agent:STAINS_UNUSUAL' in all_flags:
                uncertainty += 0.2
                overall_confidence *= 0.8
            if 'texture_agent:POSSIBLE_BLUR' in all_flags:
                uncertainty += 0.3
                overall_confidence *= 0.6
            if 'morph_agent:LOW_NUCLEI_DETECTED' in all_flags:
                 # Check if this contradicts positive prediction?
                 pass
                 
            # Calibrate confidence
            # Entropy
            entropy = -np.sum(final_probs * np.log(final_probs + 1e-9))
            uncertainty += entropy
            
        elif self.fusion_method == 'logistic':
            # Placeholder for trained model inference
            pass
            
        # 4. Final Decision
        pred_label = int(np.argmax(final_probs))
        
        # 5. Report Generation
        report = {
            "case_id": case.case_id,
            "timestamp": datetime.now().isoformat(),
            "final_prediction": pred_label,
            "probabilities": final_probs.tolist(),
            "uncertainty_score": float(uncertainty),
            "confidence_score": float(overall_confidence),
            "generated_flags": all_flags,
            "agent_summaries": {k: {"flags": v.flags, "confidence": v.confidence} for k, v in agent_outputs.items()},
            "primary_model_output": "Positive" if pred_label == 1 else "Negative"
        }
        
        return report

    def save_report(self, report: Dict[str, Any], output_dir: str):
        path = f"{output_dir}/report.json"
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)
            
        # Markdown summary
        md_path = f"{output_dir}/report.md"
        with open(md_path, 'w') as f:
            f.write(f"# Diagnostic Report for Case {report['case_id']}\n\n")
            f.write(f"**Final Prediction**: {report['primary_model_output']} (Prob: {report['probabilities'][1]:.3f})\n")
            f.write(f"**Uncertainty**: {report['uncertainty_score']:.3f}\n")
            f.write(f"**Confidence**: {report['confidence_score']:.3f}\n\n")
            
            if report['generated_flags']:
                f.write("## Quality Flags\n")
                for flag in report['generated_flags']:
                    f.write(f"- ⚠️ {flag}\n")
            
            f.write("\n## Agent Details\n")
            for agent, data in report['agent_summaries'].items():
                f.write(f"### {agent}\n")
                f.write(f"- Status: {'OK' if not data['flags'] else 'FLAGS RAISED'}\n")
