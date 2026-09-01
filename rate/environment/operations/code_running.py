#!/usr/bin/env python
# -*- coding: utf-8 -*-

import re
from copy import deepcopy
from collections import defaultdict, Counter
from typing import List, Any, Optional

from rate.llm.format import LLM_Message
from rate.system import Operation, Message
from rate.environment.prompt import PromptSetRegistry, PromptSet
from rate.llm import LLMRegistry, LLM
from rate.environment.operations.operation_registry import OperationRegistry


@OperationRegistry.register("CodeRunning")
class CodeRunning(Operation):
    def __init__(
        self,
        domain: str,
        model_name: Optional[str] = None,
        operation_description: str = "Address the given code writing problem.",
    ):
        super().__init__(operation_description)
        self.domain = domain
        self.llm = LLMRegistry.get(model_name)
        self.prompt_set = PromptSetRegistry.get(domain)

    @property
    def operation_name(self):
        return self.__class__.__name__

    async def _execute(
        self,
        raw_inputs: Message,
        neighbor_messages: List[Message],
        **kwargs
    ):
        role_prompt = self.prompt_set.get_role_prompt(self.agent_role)
        agent_role = self.prompt_set.get_role(self.agent_role)
        constraint = self.prompt_set.get_thought_constraint(self.agent_role)
        prompt = self.prompt_set.get_message_prompt(
            raw_inputs=raw_inputs, 
            neighbor_messages=neighbor_messages,
            role=self.agent_role
        )

        llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                       LLM_Message(role="user", content=prompt)]
        response = await self.llm.agen(llm_message)
        code = response.lstrip("```python\n").rstrip("\n```")
        try:
            namespace = {}
            exec(code, namespace)
            result = namespace['result']
            response += f"\nExecution result of code: {result}"
        except Exception as e:
            response += f"\nExecution failed with a bug: {e}"

        return [Message(0, self.agent_id, agent_role, self.id, raw_inputs.task, response)]




