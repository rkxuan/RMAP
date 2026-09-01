from typing import Optional

from rate.system import Agent
from rate.environment.operations import DirectAnswer
from rate.environment.agents.agent_registry import AgentRegistry
from rate.environment.prompt import PromptSetRegistry


@AgentRegistry.register('Mathematician')
class Mathematician(Agent):
    def __init__(
        self, 
        domain: str,
        model_name: Optional[str] = None
    ):
        super().__init__(domain, model_name)
        self.agent_description = "a mathematician who is good at math games, arithmetic calculation, and long-term planning."

    def build_agent(self):
        qa_operation = DirectAnswer(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation
