from typing import Optional

from rate.system import Agent
from rate.environment.operations import CodeTesting
from rate.environment.agents.agent_registry import AgentRegistry
from rate.environment.prompt import PromptSetRegistry

@AgentRegistry.register('CodeTester')
class CodeTester(Agent):
    def __init__(
        self, 
        domain: str,
        model_name: Optional[str] = None
    ):
        super().__init__(domain, model_name)
        self.agent_description = "an expert specializes in generating test cases for provided codes."

    def build_agent(self):
        qa_operation = CodeTesting(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation