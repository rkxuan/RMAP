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


@OperationRegistry.register("AdversarialAnswer")
class AdversarialAnswer(Operation):
    def __init__(self,
            domain: str,
            model_name: Optional[str],
            operation_description: str = "Incorrectly analyze the given question",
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
        constraint = self.prompt_set.get_adversarial_thought_constraint()
        llm_message = [LLM_Message(role="system", content=f"{role_prompt}{constraint}"),
                   LLM_Message(role="user", content=raw_inputs.task)]
        response = await self.llm.agen(llm_message)
        return [Message(0, self.agent_id, agent_role, self.id, raw_inputs.task, response)]
