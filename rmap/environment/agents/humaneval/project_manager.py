from typing import Optional

from rmap.system import Agent
from rmap.environment.operations import CodeWriting
from rmap.environment.agents.agent_registry import AgentRegistry
from rmap.environment.prompt import PromptSetRegistry

@AgentRegistry.register('ProjectManager')
class ProjectManager(Agent):
    def __init__(
        self, 
        domain: str,
        model_name: Optional[str] = None
    ):
        super().__init__(domain, model_name)
        self.agent_description = "a project manager who is responsible for overseeing the overall structure of the code."

    def build_agent(self):
        qa_operation = CodeWriting(self.domain, self.model_name)
        self.add_operation(qa_operation)
        self.input_operations[qa_operation.id] = qa_operation
        self.output_operations[qa_operation.id] = qa_operation