from typing import Optional

from rmap.system import Agent
from rmap.environment.operations import MathAnalyze
from rmap.environment.agents.agent_registry import AgentRegistry
from rmap.environment.prompt import PromptSetRegistry

@AgentRegistry.register('Inspector')
class Inspector(Agent):
    def __init__(
        self, 
        domain: str,
        model_name: Optional[str] = None
    ):
        super().__init__(domain, model_name)
        self.agent_description = "an inspector to check whether the logic/calculation of the problem solving and analysis process is correct or not."

    def build_agent(self):
        qa_operation = MathAnalyze(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation