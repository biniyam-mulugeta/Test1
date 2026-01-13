from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image
from agentic_pathology.data.case import Case

@dataclass
class AgentOutput:
    features: Dict[str, Any]  # Numeric features (vectors, scalars)
    artifacts: Dict[str, str] # Paths to saved artifact files (images, plots)
    flags: List[str]          # Quality control flags like 'BLURRY', 'STAIN_ISSUE'
    confidence: float = 1.0   # Reliability score of this agent's output
    metadata: Dict[str, Any] = field(default_factory=dict)

class BaseAgent(ABC):
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.name = self.__class__.__name__

    @abstractmethod
    def run(self, case: Case, inputs: Any) -> AgentOutput:
        """
        Run the agent on a specific case.
        Inputs can be a specific tile (image), a whole slide (slide obj), or other data.
        """
        pass
