import asyncio
import shortuuid
from typing import List, Tuple, Any, Optional
from abc import ABC, abstractmethod
from copy import deepcopy

from rmap.system.message import Message

class Operation(ABC):
    """
    Represents a processing unit within an agent.

    This class encapsulates the functionality for an operation in an agent, managing
    connections to other operations, handling inputs and outputs, and executing
    assigned operations asynchronously. It supports both individual and
    aggregated processing modes.

    Attributes:
        id (uuid.UUID): Unique identifier for the operation.
        output (Message): Textual output of the operation after execution.
        operation_description (str): Brief description of this operation.
        predecessors (List[Operation]): Operations that precede this operation in the agent.
        successors (List[Operation]): Operations that succeed this operation in the agent.
        agent_id (uuid.UUID): Unique Identifier for the agent to which the operation belongs
        agent_role (str): Description for the role of the agent

    Methods:
        add_predecessor (Operation):
            The addition of an operation as a predecessor of this operation, establishing a directed connection.
        add_successor (Operation):
            The addition of an operation as a successor of this operation, establishing a directed connection.
        remove_predecessor (Operation):
            The removal of an operation as a predecessor of this operation.
        remove_successor (Operation):
            The removal an operation as a successor of this operation.
        process_inputs(raw_inputs, neighbor_messages):
            The pre-processing of the input data.
        execute (raw_inputs, neighbor_messages, **kwargs):
            The asynchronous processesing of the inputs through the operation, handling each input individually.
        _execute (raw_inputs, neighbor_messages, **kwargs):
            An internal method that defines how a single input is processed by the operation.
            This method should be implemented specifically for each operation type.
    """

    def __init__(
        self,
        operation_description: str,
    ):
        self.id = None
        self.output = None
        self.operation_description = operation_description
        self.predecessors: List['Operation'] = []
        self.successors: List['Operation'] = []
        self.agent_id = None
        self.agent_role = None

    @property
    def operation_name(self) -> str:
        return self.__class__.__name__

    def add_predecessor(self, operation: 'Operation'):
        if operation not in self.predecessors:
            self.predecessors.append(operation)
            operation.successors.append(self)

    def add_successor(self, operation: 'Operation'):
        if operation not in self.successors:
            self.successors.append(operation)
            operation.predecessors.append(self)

    def remove_predecessor(self, operation: 'Operation'):
        if operation in self.predecessors:
            self.predecessors.remove(operation)
            operation.successors.remove(self)

    def remove_successor(self, operation: 'Operation'):
        if operation in self.successors:
            self.successors.remove(operation)
            operation.predecessors.remove(self)

    def process_inputs(
        self,
        raw_inputs: Message,
        neighbor_messages: Optional[List[Message]] = None,
    ) -> Tuple[Message, List[Message]]:
        # for raw_inputs
        raw_inputs = deepcopy(raw_inputs)

        # for neighbor_messages
        if not neighbor_messages:
            neighbor_messages = []
            for predecessor in self.predecessors:
                neighbor_messages.extend(predecessor.output)
        neighbor_messages = [msg for msg in neighbor_messages if not msg.EOF]
        neighbor_messages = neighbor_messages or [Message(1)]
        return raw_inputs, neighbor_messages

    async def execute(
        self,
        raw_inputs: Message,
        neighbor_messages: Optional[List[Message]] = None,
        **kwargs
    ):
        raw_inputs, neighbor_messages = self.process_inputs(raw_inputs, neighbor_messages)
        output = await self._execute(raw_inputs=raw_inputs, neighbor_messages=neighbor_messages, **kwargs)
        assert output is not None, "Output of operation {} id {} is None".format(self.__class__.__name__, self.id)
        self.output = output

    @abstractmethod
    async def _execute(
        self,
        raw_inputs,
        neighbor_messages,
        **kwargs
    ):
        """ To be overriden by the descendant class """
