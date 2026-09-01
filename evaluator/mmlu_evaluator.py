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
from dataset.base_dataset import BaseDataset
from dataset.mmlu.mmlu_dataset import record_to_system_input
from evaluator.accuracy import Accuracy

class Evaluator():
    def __init__(
        self,
        system: System,
        logger: result_logger,
        train_dataset: BaseDataset,
        val_dataset: BaseDataset,
    ):

        self._system = system
        self._logger = logger
        self._train_dataset: BaseDataset = train_dataset
        self._val_dataset: BaseDataset = val_dataset

    async def evaluate_system(
        self,
        limit_questions: Optional[int] = None,
        batch_size: int = 4,
    ) -> float:
        assert self._system is not None, "please initialize the system first"
        dataset = self._val_dataset
        print(f"Evaluating system on {dataset.__class__.__name__} split {dataset.split}")

        edgelist = None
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
            print(f"Evaluation batch: {i_batch + 1}/{num_batches}", end=" | ")
            start_ts = time.time()
            tasks = []
            for record in record_batch:
                raw_inputs = dataset.record_to_system_input(record)
                tasks.append(self._system.darun(raw_inputs))

            answers_batch = await asyncio.gather(*tasks)
            batch_time = time.time() - start_ts
            print("time: {:.3f}".format(batch_time), end=" | ")
            total_time += batch_time
            for answers, record in zip(answers_batch, record_batch):
                answer = dataset.postprocess_answer(answers)
                # print("system answer:", answer)
                correct_answer = dataset.record_to_target_answer(record)
                # print("Correct answer:", correct_answer)
                accuracy.update(answer, correct_answer)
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
    ) -> Tuple[int, str]:
        answer = self._train_dataset.postprocess_answer(answer)
        correct_answer = self._train_dataset.record_to_target_answer(record)
        return int(answer == correct_answer), f"Ground Truth is {correct_answer}, but give {answer}."

    def record_to_input(
        self,
        record: Any,
    ) -> Message:
        return record_to_system_input(record)