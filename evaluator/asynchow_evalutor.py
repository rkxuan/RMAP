import os
import json
import math
import time
import torch
import asyncio
import shortuuid
import numpy as np
import pandas as pd
from tqdm import tqdm
from copy import deepcopy
from typing import Iterable, Optional, Iterator, Union, Literal, List, Dict, Tuple, Any

from rate.system import System, Agent, Message
from rate.utils.log import result_logger
from rate.utils.globals import PromptTokens, CompletionTokens
from evaluator.accuracy import Accuracy
from dataset.asynchow.asynchow_dataset import record_to_system_input, asynchow_agent_answer_process
from dataset.asynchow.asynchow_dataset import asynchow_system_answer_process, asynchow_judge

class Evaluator():
    def __init__(
        self,
        system: System,
        logger: result_logger,
        train_dataset: List,
        val_dataset: List,
    ) -> None:

        self._system: System = system
        self._logger = logger
        self._train_dataset: List = train_dataset
        self._val_dataset: List = val_dataset

    async def evaluate_system(
        self,
        limit_questions: Optional[int] = None,
        batch_size: int = 4,
    ) -> float:

        assert self._system is not None
        dataset = self._val_dataset
        print(f"Evaluating system on asynchow split val")

        CompletionTokens.instance().reset()
        PromptTokens.instance().reset()
        accuracy = Accuracy()

        def eval_loader(batch_size: int) -> Iterator[List[Any]]:
            records = []
            for i_record, record in enumerate(dataset):
                if limit_questions is not None:
                    if i_record >= limit_questions:
                        break
                records.append(record)
                if len(records) >= batch_size:
                    yield records
                    records = []
            if len(records) > 0:
                yield records
            return

        data_len = min(len(dataset), limit_questions) if limit_questions is not None else len(dataset)
        num_batches = int(math.ceil(data_len / batch_size))

        total_time = 0
        for i_batch, record_batch in enumerate(eval_loader(batch_size=batch_size)):
            self._system.flush()
            print(f"Evaluation batch: {i_batch+1}/{num_batches}", end=" | ")
            start_ts = time.time()
            tasks = []
            for record in record_batch:
                raw_inputs = record_to_system_input(record["task"])
                tasks.append(self._system.darun(raw_inputs))

            answers_batch = await asyncio.gather(*tasks)
            batch_time = time.time() - start_ts
            print("time: {:.3f}".format(batch_time), end=" | ")
            total_time += batch_time
            for answers, record in zip(answers_batch, record_batch):
                answer = asynchow_agent_answer_process(answers)
                correct_answer = asynchow_system_answer_process(record["answer"])
                score = asynchow_judge(answer, correct_answer)
                accuracy.direct_update(score)
            accuracy.print()

        print("Done!")
        accuracy = accuracy.get()
        average_time = total_time / data_len
        self._logger.get_eval_accuracy(accuracy)
        self._logger.get_eval_time(average_time)
        return accuracy


    def evaluate_answer(
        self,
        answer: List[Message],
        record: Any,
    )->Tuple[int, str]:
        answer = asynchow_agent_answer_process(answer)
        correct_answer = asynchow_system_answer_process(record["answer"])
        return  int(asynchow_judge(answer, correct_answer)), f"Ground Truth is {correct_answer}, but give {answer}."

    def record_to_input(
        self,
        record: Any,
    )-> Message:
        return record_to_system_input(record["task"])
