#!/usr/bin/env python
# -*- coding: utf-8 -*-

from copy import deepcopy
from collections import defaultdict, Counter
from typing import List, Any, Optional
import re

from rmap.llm.format import LLM_Message
from rmap.system import Operation, Message
from rmap.environment.prompt import PromptSetRegistry, PromptSet
from rmap.llm import LLMRegistry, LLM
from rmap.environment.operations.operation_registry import OperationRegistry

@OperationRegistry.register("CodeWriting")
class CodeWriting(Operation):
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
        #print("neighbor_messages agent:", neighbor_messages[0].agent_role)
        #print("neighbor_messages text:", neighbor_messages[0].textual_output)
        #print("neighbor_messages EOF:", neighbor_messages[0].EOF)
        #print("prompt:", prompt)
        #print("response:", response)
        return [Message(0, self.agent_id, agent_role, self.id, raw_inputs.task, response)]




