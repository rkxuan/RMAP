import os
import copy
import time
import torch
import asyncio
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple, Dict, Optional, Any

from rmap.system import System

class Train_Dataset(Dataset):
    def __init__(self, train_dataset: List[Any]):
        self.train_dataset = train_dataset

    def __len__(self):
        return len(self.train_dataset)

    def __getitem__(self, idx):
        return self.train_dataset[idx]

class Post_Trainer:
    def __init__(
        self,
        system: System,
        lm: torch.nn.Module,
        dagent_encoder: torch.nn.Module,
        sagent_encoder: Optional[torch.nn.Module],
        leaf_predictor: torch.nn.Module,
        link_predictor: Optional[torch.nn.Module],
        train_dataset: List[Any],
        evaluator: Any,
        save_folder_path: str,
        logger: Any,
        nstep: int,
        ngroup: int = 8,
        ntrajectory: int = 8,
        lr=1e-4,
        device: str = 'cuda',
    ):
        system.lm = lm
        system.dagent_encoder = dagent_encoder
        system.sagent_encoder = sagent_encoder
        system.leaf_predictor = leaf_predictor
        system.link_predictor = link_predictor
        self.system = system
        # self.lm = lm
        # self.dagent_encoder = dagent_encoder
        # self.sagent_encoder = sagent_encoder
        # self.leaf_predictor = leaf_predictor
        # self.link_predictor = link_predictor
        self.train_dataset = Train_Dataset(train_dataset)
        self.evaluator = evaluator
        self.save_folder_path = save_folder_path
        self.logger = logger
        self.nstep = nstep
        self.ngroup = ngroup
        self.ntrajectory = ntrajectory
        self.lr = lr
        self.device = device

    async def trajectory_forward(
        self,
        record: Any,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], str, int, int, int]:
        # return log_probs, masks, task_id, accuracy, nagent, nedge
    
        raw_inputs = self.evaluator.record_to_input(record)

        log_probs, masks, task_id, answer, nagent, nedge = await self.system.random_darun(raw_inputs)
        is_correct, _ = self.evaluator.evaluate_answer(answer, record)
        return log_probs, masks, task_id, int(is_correct), nagent, nedge

    async def group_forward(
        self,
        record: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[torch.Tensor]], List[List[torch.Tensor]], List[str]]:
        # return group loss

        tasks = []
        for _ in range(self.ntrajectory):
            tasks.append(self.trajectory_forward(record))
        run_infos = await asyncio.gather(*tasks)

        log_probss = [info[0] for info in run_infos]
        maskss = [info[1] for info in run_infos]
        task_ids = [info[2] for info in run_infos]
        accs = [info[3] for info in run_infos]
        nagents = [info[4] for info in run_infos]
        nedges = [info[5] for info in run_infos]

        #if all(acc == 0 for acc in accs):
        #    return None, None, None, None, None

        nagent_max, nagent_min = max(nagents), min(nagents)
        nedge_max, nedge_min = max(nedges), min(nedges)
        nagent_norm = (nagent_max - nagent_min) * 2 + 1e-8
        nedge_norm = (nedge_max - nedge_min) * 2 + 1e-8
        rewards = []
    
        for acc, nagent, nedge in zip(accs, nagents, nedges):
            reward = acc - (nagent - nagent_min) / nagent_norm - (nedge - nedge_min) / nedge_norm
            rewards.append(reward)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        mean_r = rewards_tensor.mean()
        std_r = rewards_tensor.std() + 1e-8
        normed_rewards = (rewards_tensor - mean_r) / std_r
        normed_rewards.detach_()

        #print(f"accs: {accs}")
        #print(f"nagents: {nagents}")
        #print(f"nedges: {nedges}")
        #print(f"rewards: {rewards}")
        #print(f"normed_rewards: {normed_rewards}")

        traj_log_probss = torch.stack([
            torch.stack([
                lp if lp.dim() == 0 else lp.squeeze()
                for lp in log_probs
            ]).sum()
            for log_probs in log_probss
        ])

        loss = -(normed_rewards * traj_log_probss).mean()
        return loss, normed_rewards, log_probss, maskss, task_ids

    async def step_forward(
        self,
        records: List[Any],
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[List[List[torch.Tensor]]], List[List[List[torch.Tensor]]], List[List[str]]]:
        # return step reward
        group_loss = []
        group_normed_rewards = []
        group_log_probss = []
        group_maskss = []
        group_tasks_ids = []
        for record in records:
            loss, normed_rewards, log_probss, maskss, task_ids = await self.group_forward(record)
            #if loss is None:
            #    continue
            group_loss.append(loss)
            group_normed_rewards.append(normed_rewards)
            group_log_probss.append(log_probss)
            group_maskss.append(maskss)
            group_tasks_ids.append(task_ids)
        return torch.mean(torch.stack(group_loss)), group_normed_rewards, group_log_probss, group_maskss, group_tasks_ids

    async def PPO_trajectory_forward(
        self,
        record: Any,
        masks: List[torch.Tensor],
        task_id: str,
    ) -> Tuple[List[torch.Tensor]]:
        raw_inputs = self.evaluator.record_to_input(record)
        log_probs = await self.system.simulated_darun(raw_inputs, task_id, masks)
        return log_probs

    async def PPO_group_forward(
        self,
        record: Any,
        normed_rewards: torch.Tensor,
        old_log_probss: List[List[torch.Tensor]],
        maskss: List[List[torch.Tensor]],
        task_ids: List[str],
    ) -> torch.Tensor:
        tasks = []
        for task_id, masks in zip(task_ids, maskss):
            tasks.append(self.PPO_trajectory_forward(record, masks, task_id))

        new_log_probss = await asyncio.gather(*tasks)
        trajectory_losses = []
        for advantage, old_log_probs, new_log_probs in zip(normed_rewards, old_log_probss, new_log_probss):
            old_log_probs = torch.stack([
                lp if lp.dim() == 0 else lp.squeeze()
                for lp in old_log_probs
            ])
            new_log_probs = torch.stack([
                lp if lp.dim() == 0 else lp.squeeze()
                for lp in new_log_probs
            ])

            ratios = torch.exp(
                new_log_probs - old_log_probs
            )
            clipped_ratios = torch.clamp( # eps = 0.2
                ratios,
                0.8,
                1.2,
            )
            advantages = advantage.expand_as(ratios)
            token_loss = -torch.min(
                ratios * advantages,
                clipped_ratios * advantages,
            )

            trajectory_loss = token_loss.mean()
            trajectory_losses.append(trajectory_loss)
        return torch.stack(trajectory_losses).mean()

    async def PPO_step_forward(
        self,
        records: List[Any],
        group_normed_rewards: List[torch.Tensor],
        group_old_log_probss: List[List[List[torch.Tensor]]],
        group_maskss: List[List[List[torch.Tensor]]],
        group_tasks_ids: List[List[str]],
    ) -> torch.Tensor:
        group_loss = []
        group_maskss_ = copy.deepcopy(group_maskss)
        for record, normed_rewards, old_log_probss, maskss, task_ids in zip(records, group_normed_rewards, group_old_log_probss, group_maskss_, group_tasks_ids):
            #if normed_rewards is None:
            #    continue
            loss = await self.PPO_group_forward(record, normed_rewards, old_log_probss, maskss, task_ids)
            group_loss.append(loss)
        return torch.mean(torch.stack(group_loss))

    async def train(
        self,
    ):
        if self.system.sagent_encoder is not None:
            enc_dec_modules = [
                self.system.dagent_encoder,
                self.system.sagent_encoder,
                self.system.leaf_predictor,
                self.system.link_predictor,
            ]
        else:
            enc_dec_modules = [
                self.system.dagent_encoder,
                self.system.leaf_predictor,
            ]

        optimizer = torch.optim.Adam(
            params=[
                p
                for m in enc_dec_modules
                for p in m.parameters()
                if p.requires_grad
            ],
            lr=self.lr,
        )

        loader = DataLoader(
            self.train_dataset,
            batch_size=self.ngroup,
            shuffle=True,
            collate_fn=lambda x: x,
        )

        def infinite_loader(loader):
            while True:
                yield from loader

        loader_iter = infinite_loader(loader)
        for step in range(self.nstep):
            start_time = time.time()
            self.system.flush()
            records = next(loader_iter)
            optimizer.zero_grad()
            (
                loss,
                group_normed_rewards,
                group_old_log_probss,
                group_maskss,
                group_tasks_ids,
            ) = await self.step_forward(records)
            loss.backward()
            optimizer.step()

        
            group_old_log_probss = [
                [[lp.detach() for lp in traj] for traj in record_lps]
                for record_lps in group_old_log_probss
            ]
            group_maskss = [
                [[m.detach() for m in masks] for masks in maskss]
                for maskss in group_maskss
            ]
            group_normed_rewards = [nr.detach() for nr in group_normed_rewards]

            for _ in range(9): # with clipping
                optimizer.zero_grad()
                loss = await self.PPO_step_forward(
                    records,
                    group_normed_rewards,
                    group_old_log_probss,
                    group_maskss,
                    group_tasks_ids,
                )
                loss.backward()
                optimizer.step()


            step_info = f"Step {step} | Loss: {loss.item():.4f} | Time: {time.time() - start_time:.4f}"
            print(step_info)
            self.logger.get_post_train_batch_record(step_info)

            if step % 5 == 4:
                if self.system.sagent_encoder is not None:
                    sencoder_state = copy.deepcopy(self.system.sagent_encoder.state_dict())
                    dencoder_state = copy.deepcopy(self.system.dagent_encoder.state_dict())
                    leaf_predictor_state = copy.deepcopy(self.system.leaf_predictor.state_dict())
                    link_predictor_state = copy.deepcopy(self.system.link_predictor.state_dict())

                    torch.save(sencoder_state, os.path.join(self.save_folder_path,
                                                            self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_True_sagent_encoder.pth"))
                    torch.save(dencoder_state, os.path.join(self.save_folder_path,
                                                            self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_True_dagent_encoder.pth"))
                    torch.save(leaf_predictor_state, os.path.join(self.save_folder_path,
                                                                  self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_True_leaf_predictor.pth"))
                    torch.save(link_predictor_state, os.path.join(self.save_folder_path,
                                                                  self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_True_link_predictor.pth"))
                else:
                    dencoder_state = copy.deepcopy(self.system.dagent_encoder.state_dict())
                    leaf_predictor_state = copy.deepcopy(self.system.leaf_predictor.state_dict())

                    torch.save(dencoder_state, os.path.join(self.save_folder_path,
                                                            self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_False_dagent_encoder.pth"))
                    torch.save(leaf_predictor_state, os.path.join(self.save_folder_path,
                                                                  self.system.model_name + "_" + self.system.agent_semantic + f"_PostTrain{step + 1}" + "_False_leaf_predictor.pth"))
