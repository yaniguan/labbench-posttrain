"""Pluggable execution backends (`TorchLocalEngine` for 0-1 GPU & CI; `NeMoRLEngine` for 4-8x A100/H100 clusters)."""
from __future__ import annotations

import copy
import gc
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import torch
import yaml

from labpt_nemo_rl.config_validation import compose_recipe, validate_nemo_rl_yaml
from labpt_nemo_rl.interfaces import NEMO_RL_AVAILABLE
from labrl.core.types import RewardPacket, StageArtifact
from posttrain.batching import clone_frozen, safe_deepcopy_model
from posttrain.distill_opd import train_tropd
from posttrain.dpo import train_dpo
from posttrain.gpu_eval import (
    adapt_completion_for_chat_mode,
    format_chat_prompt,
    save_adapter_checkpoint,
)
from posttrain.grpo import train_grpo
from posttrain.mpo import train_mpo
from posttrain.ppo import train_ppo
from posttrain.rl_common import batched_greedy_generate, generate_rollouts
from posttrain.sft import train_sft


class ExecutionEngine(ABC):
    """Hardware-agnostic execution backend consumed by `PostTrainPipeline`."""

    name: str = "base"

    @abstractmethod
    def run_stage(
        self,
        stage: Any,
        *,
        corpus: Any,
        env: Any,
        base_model_name: str,
        upstream: StageArtifact | None,
        output_dir: Path | None,
        seed: int = 0,
    ) -> StageArtifact:
        raise NotImplementedError


class TorchLocalEngine(ExecutionEngine):
    """Zero-dependency PyTorch backend for CPU smoke tests (`smoke=True`) and single-GPU HF+LoRA jobs."""

    name = "torch_local"

    def __init__(
        self,
        *,
        smoke: bool = False,
        checkpoint_root: str | Path | None = None,
        lora_only_checkpoints: bool = False,
        gradient_checkpointing: bool = False,
        chat_template: bool = False,
        enable_thinking: bool = True,
        eval_batch_size: int = 1,
        release_upstream_gpu_models: bool = False,
        stage_eval_hook: Callable[[str, Any, Any], dict[str, Any]] | None = None,
    ) -> None:
        self.smoke = bool(smoke)
        self.checkpoint_root = Path(checkpoint_root) if checkpoint_root is not None else None
        self.lora_only_checkpoints = bool(lora_only_checkpoints)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.chat_template = bool(chat_template)
        self.enable_thinking = bool(enable_thinking)
        self.eval_batch_size = max(1, int(eval_batch_size))
        self.release_upstream_gpu_models = bool(release_upstream_gpu_models)
        self.stage_eval_hook = stage_eval_hook

    def _init_model_and_tokenizer(self, base_model_name: str, seed: int):
        if self.smoke or base_model_name in ("tiny", ""):
            from posttrain.tiny import build_tiny_lm

            return build_tiny_lm(seed=seed, n_positions=1536)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        tok = AutoTokenizer.from_pretrained(base_model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(base_model_name, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(base_model_name, torch_dtype=dtype)
        if hasattr(model, "config"):
            model.config.use_cache = False
        if torch.cuda.is_available():
            model = model.to("cuda")
        return model, tok

    def _fmt_prompt(self, tokenizer: Any, prompt: str) -> str:
        if not self.chat_template or self.smoke:
            return prompt
        return format_chat_prompt(tokenizer, prompt, enable_thinking=self.enable_thinking)

    def _fmt_comp(self, completion: str) -> str:
        if not self.chat_template or self.smoke:
            return completion
        return adapt_completion_for_chat_mode(completion, enable_thinking=self.enable_thinking)

    def _maybe_enable_grad_ckpt(self, model: Any) -> None:
        if self.gradient_checkpointing and not self.smoke and hasattr(model, "gradient_checkpointing_enable"):
            if hasattr(model, "config"):
                model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    def _maybe_disable_grad_ckpt_for_gen(self, model: Any) -> bool:
        was_gc = (
            bool(model.is_activation_checkpointing)
            if hasattr(model, "is_activation_checkpointing")
            else bool(getattr(model, "is_gradient_checkpointing", False))
        )
        if was_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True
        return was_gc

    def _restore_grad_ckpt_after_gen(self, model: Any, was_gc: bool) -> None:
        if was_gc:
            self._maybe_enable_grad_ckpt(model)

    def run_stage(
        self,
        stage: Any,
        *,
        corpus: Any,
        env: Any,
        base_model_name: str,
        upstream: StageArtifact | None,
        output_dir: Path | None,
        seed: int = 0,
    ) -> StageArtifact:
        method = stage.method
        split_sig = corpus.split_guard.signature
        max_len = 1024 if self.smoke else int(getattr(stage, "max_length", 1536))
        ckpt_dir = self.checkpoint_root if self.checkpoint_root is not None else output_dir
        ckpt = str(ckpt_dir / f"{stage.name}.pt") if ckpt_dir else None

        upstream_stage = upstream.stage_name if upstream is not None else None
        upstream_ckpt = upstream.checkpoint_path if upstream is not None else None
        if upstream is not None and upstream.model is not None and upstream.tokenizer is not None:
            tokenizer = upstream.tokenizer
            sft_ref = upstream.sft_reference if upstream.sft_reference is not None else clone_frozen(upstream.model)
            sft_anchor_path = upstream.sft_anchor_path or upstream.checkpoint_path
            if method == "eval":
                model = upstream.model
            elif self.release_upstream_gpu_models and not self.smoke:
                model = upstream.model
                upstream.model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                model = safe_deepcopy_model(upstream.model, enable_grad_ckpt=self.gradient_checkpointing and not self.smoke)
        else:
            model, tokenizer = self._init_model_and_tokenizer(base_model_name, seed)
            sft_ref = None if method == "sft" else clone_frozen(model)
            sft_anchor_path = None

        if method == "sft":
            raw_rows = corpus.to_sft(split="train", limit=6 if self.smoke else stage.dataset_limit, seed=seed)
            rows = [
                {**r, "prompt": self._fmt_prompt(tokenizer, r["prompt"]), "completion": self._fmt_comp(r["completion"])}
                for r in raw_rows
            ]
            if self.gradient_checkpointing and not self.smoke:
                self._maybe_enable_grad_ckpt(model)
            out = train_sft(
                rows,
                steps=2 if self.smoke else stage.steps,
                batch_size=2 if self.smoke else int(getattr(stage, "batch_size", 2)),
                lr=1e-3 if self.smoke else stage.lr,
                use_lora=bool(stage.use_lora),
                lora_r=getattr(stage, "lora_r", None),
                lora_alpha=getattr(stage, "lora_alpha", None),
                seed=seed,
                max_length=max_len,
                model=model,
                tokenizer=tokenizer,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            trained_sft = out["model"]
            if self.gradient_checkpointing and not self.smoke:
                self._maybe_enable_grad_ckpt(trained_sft)
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, trained_sft, step=2 if self.smoke else stage.steps, extra={"method": "sft"})
            frozen_sft = clone_frozen(trained_sft)
            if hasattr(frozen_sft, "config"):
                frozen_sft.config.use_cache = False
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(trained_sft)
                hook_metrics = self.stage_eval_hook("sft", trained_sft, tokenizer)
                self._restore_grad_ckpt_after_gen(trained_sft, was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="sft",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=ckpt or "in_memory_sft_anchor",
                model=trained_sft,
                tokenizer=out["tokenizer"],
                sft_reference=frozen_sft,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "num_examples": len(rows),
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "dpo":
            raw_pairs = corpus.to_preference(split="train", limit=6 if self.smoke else stage.dataset_limit, seed=seed)
            pairs = [
                {
                    **p,
                    "prompt": self._fmt_prompt(tokenizer, p["prompt"]),
                    "chosen": self._fmt_comp(p["chosen"]),
                    "rejected": self._fmt_comp(p["rejected"]),
                }
                for p in raw_pairs
            ]
            self._maybe_enable_grad_ckpt(model)
            out = train_dpo(
                pairs,
                beta=stage.beta,
                sft_coef=stage.sft_coef,
                steps=2 if self.smoke else stage.steps,
                batch_size=2 if self.smoke else int(getattr(stage, "batch_size", 2)),
                lr=1e-3 if self.smoke else stage.lr,
                max_length=max_len,
                seed=seed,
                model=model,
                tokenizer=tokenizer,
                reference=sft_ref,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, out["model"], step=2 if self.smoke else stage.steps, extra={"method": "dpo"})
            dpo_rows = out["logger"].rows
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(out["model"])
                hook_metrics = self.stage_eval_hook("dpo", out["model"], tokenizer)
                self._restore_grad_ckpt_after_gen(out["model"], was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="dpo",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=sft_anchor_path,
                model=out["model"],
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "kl_to_sft_curve": [round(float(h.kl_to_sft or 0.0), 6) for h in dpo_rows],
                    "final_kl_to_sft": round(float(dpo_rows[-1].kl_to_sft or 0.0), 6) if dpo_rows else 0.0,
                    "reference_unchanged": out["reference_unchanged"],
                    "likelihood_displacement": out["likelihood_displacement"],
                    "num_pairs": len(pairs),
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "mpo":
            raw_records = corpus.to_mpo(split="train", limit=6 if self.smoke else stage.dataset_limit, seed=seed)
            records = []
            for r in raw_records:
                nr = {**r, "prompt": self._fmt_prompt(tokenizer, str(r["prompt"]))}
                if "chosen" in nr:
                    nr["chosen"] = self._fmt_comp(str(nr["chosen"]))
                if "rejected" in nr:
                    nr["rejected"] = self._fmt_comp(str(nr["rejected"]))
                if "completion" in nr:
                    nr["completion"] = self._fmt_comp(str(nr["completion"]))
                records.append(nr)
            self._maybe_enable_grad_ckpt(model)
            out = train_mpo(
                records,
                beta=stage.beta,
                preference_weight=stage.preference_weight,
                bco_weight=stage.bco_weight,
                sft_weight=stage.sft_weight,
                reward_shift_momentum=stage.reward_shift_momentum,
                steps=2 if self.smoke else stage.steps,
                batch_size=4 if self.smoke else int(getattr(stage, "batch_size", 4)),
                lr=1e-3 if self.smoke else stage.lr,
                max_length=max_len,
                seed=seed,
                model=model,
                tokenizer=tokenizer,
                reference=sft_ref,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, out["model"], step=2 if self.smoke else stage.steps, extra={"method": "mpo"})
            mpo_rows = out["logger"].rows
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(out["model"])
                hook_metrics = self.stage_eval_hook("mpo", out["model"], tokenizer)
                self._restore_grad_ckpt_after_gen(out["model"], was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="mpo",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=sft_anchor_path,
                model=out["model"],
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "kl_to_sft_curve": [round(float(h.kl_to_sft or 0.0), 6) for h in mpo_rows],
                    "final_kl_to_sft": round(float(mpo_rows[-1].kl_to_sft or 0.0), 6) if mpo_rows else 0.0,
                    "reference_unchanged": out["reference_unchanged"],
                    "reward_shift": out["reward_shift"],
                    "reward_shift_history": [round(float(x), 6) for x in out["reward_shift_history"]],
                    "num_records": len(records),
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "tropd":
            raw_prompts = corpus.to_rl_prompts(split="train", limit=2 if self.smoke else stage.dataset_limit, seed=seed)
            prompts = [{**p, "prompt": self._fmt_prompt(tokenizer, str(p["prompt"]))} for p in raw_prompts]
            self._maybe_enable_grad_ckpt(model)
            out = train_tropd(
                prompts,
                env.posttrain_reward_fn(),
                teachers=[sft_ref],
                proximal_alpha=stage.proximal_alpha,
                distill_weight=stage.distill_weight,
                task_reward_weight=stage.task_reward_weight,
                group_size=2 if self.smoke else stage.group_size,
                prompts_per_step=None if self.smoke else getattr(stage, "prompts_per_step", None),
                batched_group=False if self.smoke else bool(getattr(stage, "batched_group", False)),
                max_new_tokens=8 if self.smoke else stage.max_new_tokens,
                steps=2 if self.smoke else stage.steps,
                lr=1e-3 if self.smoke else stage.lr,
                seed=seed,
                model=model,
                tokenizer=tokenizer,
                reference=sft_ref,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, out["model"], step=2 if self.smoke else stage.steps, extra={"method": "tropd"})
            tropd_rows = out["logger"].rows
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(out["model"])
                hook_metrics = self.stage_eval_hook("tropd", out["model"], tokenizer)
                self._restore_grad_ckpt_after_gen(out["model"], was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="tropd",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=sft_anchor_path,
                model=out["model"],
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "reward_curve": [round(float(h.reward_mean or 0.0), 6) for h in tropd_rows],
                    "approx_kl_curve": [round(float(h.approx_kl or 0.0), 6) for h in tropd_rows],
                    "final_kl_to_sft": round(float(tropd_rows[-1].approx_kl or 0.0), 6) if tropd_rows else 0.0,
                    "reference_unchanged": out["reference_unchanged"],
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "ppo":
            raw_prompts = corpus.to_rl_prompts(split="train", limit=2 if self.smoke else stage.dataset_limit, seed=seed)
            prompts = [{**p, "prompt": self._fmt_prompt(tokenizer, str(p["prompt"]))} for p in raw_prompts]
            self._maybe_enable_grad_ckpt(model)
            out = train_ppo(
                prompts,
                env.posttrain_reward_fn(),
                kl_coef=stage.kl_coef,
                kl_estimator="k3",
                kl_in_reward=True,
                eps_low=stage.clip_range[0],
                eps_high=stage.clip_range[1],
                vapo_length_adaptive_lam=stage.vapo_length_adaptive_lam,
                positive_nll_coef=stage.positive_nll_coef,
                group_size=2 if self.smoke else stage.group_size,
                prompts_per_step=None if self.smoke else getattr(stage, "prompts_per_step", None),
                batched_group=False if self.smoke else bool(getattr(stage, "batched_group", False)),
                max_new_tokens=8 if self.smoke else stage.max_new_tokens,
                steps=2 if self.smoke else stage.steps,
                lr=1e-3 if self.smoke else stage.lr,
                seed=seed,
                model=model,
                tokenizer=tokenizer,
                reference=sft_ref,
                sft_anchor=sft_ref,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, out["model"], step=2 if self.smoke else stage.steps, extra={"method": "ppo"})
            ppo_rows = out["logger"].rows
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(out["model"])
                hook_metrics = self.stage_eval_hook("ppo", out["model"], tokenizer)
                self._restore_grad_ckpt_after_gen(out["model"], was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="ppo",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=sft_anchor_path,
                model=out["model"],
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "reward_curve": [round(float(h.reward_mean or 0.0), 6) for h in ppo_rows],
                    "kl_to_sft_curve": [round(float(h.kl_to_sft or 0.0), 6) for h in ppo_rows],
                    "final_kl_to_sft": round(float(ppo_rows[-1].kl_to_sft or 0.0), 6) if ppo_rows else 0.0,
                    "reference_unchanged": out["reference_unchanged"],
                    "sft_anchor_unchanged": out["sft_anchor_unchanged"],
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "grpo":
            raw_prompts = corpus.to_rl_prompts(split="train", limit=2 if self.smoke else stage.dataset_limit, seed=seed)
            prompts = [{**p, "prompt": self._fmt_prompt(tokenizer, str(p["prompt"]))} for p in raw_prompts]
            seq_ratios = bool(stage.sequence_level_ratios or getattr(stage, "advantage", "") == "gspo")
            # During generation-heavy GRPO, disable gradient checkpointing if micro_batch_size bounds VRAM,
            # or toggle KV cache cleanly; keep gradient checkpointing active when requested.
            self._maybe_enable_grad_ckpt(model)
            out = train_grpo(
                prompts,
                env.posttrain_reward_fn(),
                kl_coef=stage.kl_coef,
                kl_estimator="k3",
                eps_low=stage.clip_range[0],
                eps_high=stage.clip_range[1],
                dual_clip_c=3.0,
                sequence_level_ratios=seq_ratios,
                token_level=not seq_ratios,
                advantage_mode=stage.advantage,
                gdpo_weights=stage.gdpo_weights,
                dynamic_sampling=False if self.smoke else stage.dynamic_sampling,
                dynamic_sampling_max_rounds=2 if self.smoke else stage.dynamic_sampling_max_rounds,
                overlong_filtering=not self.smoke,
                stop_properly_coef=0.2,
                reasoning_length_coef=stage.reasoning_length_coef,
                overlong_buffer_length=6 if self.smoke else min(192, max(16, int(stage.max_new_tokens) // 3)),
                overlong_buffer_penalty=0.3,
                use_is_correction=stage.use_is_correction,
                is_mode="icepop",
                group_size=4 if self.smoke else stage.group_size,
                prompts_per_step=None if self.smoke else getattr(stage, "prompts_per_step", None),
                batched_group=False if self.smoke else bool(getattr(stage, "batched_group", False)),
                micro_batch_size=None if self.smoke else getattr(stage, "micro_batch_size", None),
                max_new_tokens=8 if self.smoke else stage.max_new_tokens,
                steps=2 if self.smoke else stage.steps,
                lr=1e-3 if self.smoke else stage.lr,
                seed=seed,
                model=model,
                tokenizer=tokenizer,
                reference=sft_ref,
                sft_anchor=sft_ref,
                checkpoint_path=None if self.lora_only_checkpoints else ckpt,
            )
            receipt = {}
            if self.lora_only_checkpoints and ckpt:
                receipt = save_adapter_checkpoint(ckpt, out["model"], step=2 if self.smoke else stage.steps, extra={"method": "grpo", "advantage": stage.advantage})
            grpo_rows = out["logger"].rows
            hook_metrics = {}
            if self.stage_eval_hook is not None:
                was_gc = self._maybe_disable_grad_ckpt_for_gen(out["model"])
                hook_metrics = self.stage_eval_hook("grpo", out["model"], tokenizer)
                self._restore_grad_ckpt_after_gen(out["model"], was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="grpo",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                checkpoint_path=ckpt,
                sft_anchor_path=sft_anchor_path,
                model=out["model"],
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics={
                    "final_loss": out["final_loss"],
                    "loss_curve": [round(float(x), 6) for x in out["losses"]],
                    "reward_curve": [round(float(h.reward_mean or 0.0), 6) for h in grpo_rows],
                    "gold_curve": [round(float(h.gold_metric or 0.0), 6) for h in grpo_rows],
                    "kl_to_sft_curve": [round(float(h.kl_to_sft or 0.0), 6) for h in grpo_rows],
                    "final_train_reward": round(float(grpo_rows[-1].reward_mean or 0.0), 6) if grpo_rows else 0.0,
                    "final_kl_to_sft": round(float(grpo_rows[-1].kl_to_sft or 0.0), 6) if grpo_rows else 0.0,
                    "kl_anchor_violations": out["kl_anchor_violations"],
                    "reference_unchanged": out["reference_unchanged"],
                    "sft_anchor_unchanged": out["sft_anchor_unchanged"],
                    "upstream_stage": upstream_stage,
                    "upstream_checkpoint": upstream_ckpt,
                    **receipt,
                    **hook_metrics,
                },
            )

        if method == "eval":
            from labrl.core.registry import ENV_REGISTRY
            from labrl.envs import make_verifiable_env

            eval_metrics: dict[str, float] = {}
            default_env = corpus.default_env_name()
            was_gc = self._maybe_disable_grad_ckpt_for_gen(model)
            try:
                for sp in stage.splits:
                    sp_prompts = corpus.to_rl_prompts(split=sp, limit=2 if self.smoke else stage.limit_per_split, seed=seed)
                    sp_env = env
                    if default_env in ENV_REGISTRY and (env is None or getattr(env, "name", default_env) == default_env):
                        try:
                            sp_env = make_verifiable_env(default_env, split=sp, seed=seed)
                        except TypeError:
                            sp_env = env
                    rf = sp_env.posttrain_reward_fn()
                    fmt_texts = [self._fmt_prompt(tokenizer, p["prompt"]) for p in sp_prompts]
                    if not self.smoke and self.eval_batch_size > 1:
                        gen_rows = batched_greedy_generate(
                            model,
                            tokenizer,
                            fmt_texts,
                            max_new_tokens=stage.max_new_tokens,
                            batch_size=self.eval_batch_size,
                        )
                        pkts = [
                            RewardPacket.from_any(rf(p["prompt"], g["completion"], p))
                            for p, g in zip(sp_prompts, gen_rows)
                        ]
                    else:
                        rollouts = generate_rollouts(
                            model,
                            tokenizer,
                            fmt_texts,
                            sp_prompts,
                            group_size=1,
                            max_new=8 if self.smoke else stage.max_new_tokens,
                            temperature=0.0,
                            seed=seed,
                        )
                        pkts = [RewardPacket.from_any(rf(r.meta.get("prompt", r.prompt), r.completion, r.meta)) for r in rollouts]
                    eval_metrics[f"{sp}/scalar_reward_mean"] = sum(p.scalar for p in pkts) / max(len(pkts), 1)
                    eval_metrics[f"{sp}/parse_rate"] = sum(float(p.parsed) for p in pkts) / max(len(pkts), 1)
            finally:
                self._restore_grad_ckpt_after_gen(model, was_gc)
            return StageArtifact(
                stage_name=stage.name,
                method="eval",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=split_sig,
                sft_anchor_path=sft_anchor_path,
                model=model,
                tokenizer=tokenizer,
                sft_reference=sft_ref,
                metrics=eval_metrics,
            )

        raise ValueError(f"Unsupported stage method {method!r} on TorchLocalEngine")


class NeMoRLEngine(ExecutionEngine):
    """Multi-GPU / multi-node NeMo-RL (`yaniguan/RL`) backend compiler & launcher."""

    name = "nemo"

    def __init__(
        self,
        *,
        hardware_axis: str = "node_8xa100_colocated",
        model_axis: str = "qwen3_8b",
        launch: bool = False,
    ) -> None:
        self.hardware_axis = hardware_axis
        self.model_axis = model_axis
        self.launch = bool(launch)

    @staticmethod
    def _resolve_domain_axis(corpus: Any) -> str:
        cname = getattr(corpus, "name", "")
        if cname == "calisol23":
            return "calisol_conductivity"
        if cname == "lab_v0":
            return "operator_multiturn"
        if cname == "bioprobench":
            tasks = tuple(getattr(corpus, "tasks", ()) or ())
            if "gen" in tasks:
                return "bioenvs_gen"
            return "bioenvs_pqa_ord_err"
        return "bioenvs_pqa_ord_err"

    @staticmethod
    def _resolve_algo_axis(stage: Any) -> str:
        method = str(getattr(stage, "method", ""))
        if method == "grpo":
            adv = str(getattr(stage, "advantage", "gdpo"))
            if adv == "gspo" or bool(getattr(stage, "sequence_level_ratios", False)):
                return "gspo_longcot"
            if adv == "gdpo":
                return "gdpo_multireward"
            return "dapo"
        if method == "dpo" and str(getattr(stage, "variant", "dpo")) != "dpo":
            raise ValueError(
                f"Unsupported NeMo-RL stage variant {getattr(stage, 'variant', None)!r} for method 'dpo'"
            )
        if method == "mpo":
            raise NotImplementedError(
                "Hybrid MPO (DPO + BCO + EMA reward-shift) is not implemented in pinned "
                "yaniguan/RL@a7299bc888e4b001020493d976f722513e57e68c; use TorchLocalEngine for MPO "
                "or method='dpo' on NeMoRLEngine (#52)."
            )
        algo_map = {
            "sft": "sft",
            "dpo": "dpo",
            "tropd": "tropd_distill",
            "ppo": "ppo",
        }
        if method not in algo_map:
            raise ValueError(
                f"Unsupported NeMo-RL stage method {method!r}; "
                f"supported methods: {sorted([*algo_map.keys(), 'grpo', 'eval'])}"
            )
        return algo_map[method]

    @staticmethod
    def _resolve_nemo_entrypoint(method: str) -> str:
        if method == "mpo":
            raise NotImplementedError(
                "Hybrid MPO is not implemented on the yaniguan/RL fork backend (#52)."
            )
        if method == "sft":
            return "nemo_rl.algorithms.sft.sft_train"
        if method == "dpo":
            return "nemo_rl.algorithms.dpo.dpo_train"
        if method == "ppo":
            return "nemo_rl.algorithms.ppo.ppo_train"
        return "nemo_rl.algorithms.grpo.grpo_train"

    def run_stage(
        self,
        stage: Any,
        *,
        corpus: Any,
        env: Any,
        base_model_name: str,
        upstream: StageArtifact | None,
        output_dir: Path | None,
        seed: int = 0,
    ) -> StageArtifact:
        method = str(getattr(stage, "method", ""))
        domain_axis = self._resolve_domain_axis(corpus)
        upstream_stage = upstream.stage_name if upstream is not None else None
        upstream_ckpt = upstream.checkpoint_path if upstream is not None else None

        if method == "eval":
            eval_ckpt = upstream_ckpt or base_model_name
            eval_anchor = (upstream.sft_anchor_path or upstream_ckpt) if upstream is not None else None
            yaml_path = None
            if output_dir:
                nemo_dir = output_dir / "nemo_configs"
                nemo_dir.mkdir(parents=True, exist_ok=True)
                yaml_path = nemo_dir / f"{stage.name}.yaml"
                eval_spec = {
                    "eval": {
                        "checkpoint_path": eval_ckpt,
                        "sft_anchor_path": eval_anchor,
                        "domain": domain_axis,
                        "splits": list(getattr(stage, "splits", ("test",))),
                    }
                }
                yaml_path.write_text(yaml.safe_dump(eval_spec, sort_keys=False), encoding="utf-8")
            return StageArtifact(
                stage_name=stage.name,
                method="eval",
                base_model_name=base_model_name,
                corpus_name=corpus.name,
                split_signature=corpus.split_guard.signature,
                status="compiled",
                checkpoint_path=eval_ckpt,
                sft_anchor_path=eval_anchor,
                metrics={
                    "status": "compiled",
                    "nemo_rl_available": NEMO_RL_AVAILABLE,
                    "compiled_yaml": str(yaml_path) if yaml_path else None,
                    "actor_init_path": eval_ckpt,
                    "sft_anchor_path": eval_anchor,
                    "upstream_stage": upstream_stage,
                },
            )

        algo_axis = self._resolve_algo_axis(stage)
        entrypoint = self._resolve_nemo_entrypoint(method)
        ckpt_dir = (
            (output_dir / "checkpoints" / str(stage.name)).as_posix()
            if output_dir
            else f"outputs/nemo_checkpoints/{stage.name}"
        )
        actor_init = upstream_ckpt if upstream_ckpt else base_model_name
        if method == "sft":
            resolved_sft_anchor = (
                upstream.sft_anchor_path if (upstream and upstream.sft_anchor_path) else ckpt_dir
            )
        else:
            resolved_sft_anchor = (
                (upstream.sft_anchor_path or upstream_ckpt) if upstream is not None else None
            )

        overrides = [
            f"policy.model_name={actor_init}",
            f"checkpointing.checkpoint_dir={ckpt_dir}",
        ]
        if resolved_sft_anchor and method != "sft":
            overrides.append(f"policy.reference_model_name={resolved_sft_anchor}")

        cfg = compose_recipe(
            algo=algo_axis,
            domain=domain_axis,
            model=self.model_axis,
            hardware=self.hardware_axis,
            overrides=overrides,
        )
        export_cfg = {k: v for k, v in cfg.items() if k != "recipe_meta"}
        validate_nemo_rl_yaml(export_cfg, source=f"nemo_{stage.name}")

        yaml_path = None
        if output_dir:
            nemo_dir = output_dir / "nemo_configs"
            nemo_dir.mkdir(parents=True, exist_ok=True)
            yaml_path = nemo_dir / f"{stage.name}.yaml"
            yaml_path.write_text(yaml.safe_dump(export_cfg, sort_keys=False), encoding="utf-8")

        stage_status = "compiled"
        if self.launch and NEMO_RL_AVAILABLE:
            from scripts.posttrain.run_nemo_rl import launch_nemo_rl

            launch_yaml = yaml_path
            if launch_yaml is None:
                launch_yaml = Path("outputs/nemo_configs") / f"{stage.name}.yaml"
                launch_yaml.parent.mkdir(parents=True, exist_ok=True)
                launch_yaml.write_text(yaml.safe_dump(export_cfg, sort_keys=False), encoding="utf-8")
            run_out = launch_nemo_rl(export_cfg, launch_yaml, algo=algo_axis)
            stage_status = str(run_out.get("status", "ran"))

        return StageArtifact(
            stage_name=stage.name,
            method=stage.method,
            base_model_name=base_model_name,
            corpus_name=corpus.name,
            split_signature=corpus.split_guard.signature,
            status=stage_status,
            checkpoint_path=ckpt_dir,
            sft_anchor_path=resolved_sft_anchor,
            metrics={
                "status": stage_status,
                "nemo_rl_available": NEMO_RL_AVAILABLE,
                "compiled_yaml": str(yaml_path) if yaml_path else None,
                "algo_axis": algo_axis,
                "domain_axis": domain_axis,
                "hardware_axis": self.hardware_axis,
                "nemo_entrypoint": entrypoint,
                "actor_init_path": actor_init,
                "sft_anchor_path": resolved_sft_anchor,
                "upstream_stage": upstream_stage,
                "upstream_checkpoint": upstream_ckpt,
            },
        )


def resolve_engine(engine: str | ExecutionEngine = "auto", *, smoke: bool = False) -> ExecutionEngine:
    if isinstance(engine, ExecutionEngine):
        return engine
    if engine == "auto":
        if smoke or not NEMO_RL_AVAILABLE:
            return TorchLocalEngine(smoke=smoke)
        return NeMoRLEngine()
    if engine in ("torch", "torch_local", "local"):
        return TorchLocalEngine(smoke=smoke)
    if engine in ("nemo", "nemo_rl"):
        return NeMoRLEngine()
    raise ValueError(f"Unknown engine {engine!r}; choose 'auto', 'torch_local', or 'nemo'")


__all__ = [
    "ExecutionEngine",
    "NeMoRLEngine",
    "TorchLocalEngine",
    "resolve_engine",
]
