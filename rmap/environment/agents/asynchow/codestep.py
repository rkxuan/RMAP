from typing import Optional

from rmap.system import Agent
from rmap.environment.operations import CodeRunning
from rmap.environment.agents.agent_registry import AgentRegistry
from rmap.environment.prompt import PromptSetRegistry

@AgentRegistry.register('AsyncCodeStep')
class AsyncCodeStep(Agent):
    def __init__(
        self, 
        domain: str,
        model_name: Optional[str] = None
    ):
        super().__init__(domain, model_name)
        self.agent_description = "an agent to generate code for asynchronous planning based on previous designs."

    def build_agent(self):
        qa_operation = CodeRunning(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation