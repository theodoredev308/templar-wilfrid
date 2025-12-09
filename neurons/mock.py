import argparse
import asyncio
import concurrent.futures
import hashlib
import os
import random
import sys
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from io import StringIO
from time import perf_counter
from types import SimpleNamespace
from typing import Deque, cast

import bittensor as bt
import numpy as np
import torch
import uvloop
from torch.amp.grad_scaler import GradScaler
from torch.distributed.tensor import DTensor as DT

import tplr
from neurons import BaseNode, Trainer
from neurons.base_node import CPU_COUNT
from tplr import model_factory
from tplr.distributed import dist_helper
import pickle

# GPU optimizations
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

class NullMetricsLogger:
    def log(self, *_args, **_kwargs) -> None:
        return


@contextmanager
def timer(name: str, wandb_obj=None, step=None, metrics_logger=None):
    start = perf_counter()
    yield
    duration = perf_counter() - start
    tplr.logger.debug(f"{name} took {duration:.2f}s")
    if wandb_obj and step is not None:
        wandb_obj.log({f"validator/{name}": duration}, step=step)
    if metrics_logger and step is not None:
        metrics_logger.log(
            measurement="timing", tags={"window": step}, fields={name: duration}
        )

class MockValidator(BaseNode, Trainer):
    # Command line config items.
    def mockvalidator_config():
        parser = argparse.ArgumentParser(description="MockValidator script")
        parser.add_argument(
            "--netuid", type=int, default=3, help="Bittensor network UID."
        )
        parser.add_argument(
            "--device", type=str, default="cuda", help="Device to use for training"
        )
        parser.add_argument("--debug", action="store_true", help="Enable debug logging")
        parser.add_argument("--trace", action="store_true", help="Enable trace logging")
        parser.add_argument(
            "--project", type=str, default="templar", help="Wandb project."
        )
        parser.add_argument(
            "--profile-iters",
            type=int,
            default=0,
            help="Active iterations per Torch‑Profiler trace (0 = disable)",
        )
        parser.add_argument(
            "--profile-dir",
            type=str,
            default="./log/profiler",
            help="Directory to save profiler traces",
        )
        bt.subtensor.add_args(parser)
        bt.logging.add_args(parser)
        bt.wallet.add_args(parser)
        config = bt.config(parser)
        if config.debug:
            tplr.debug()
        if config.trace:
            tplr.trace()

        return config

    def __init__(self):
        tplr.logger.debug("Starting initialization...")

        # Init config and load hparams
        self.config = MockValidator.mockvalidator_config()
        # ---------------------------------------------------------------------
        # Distributed initialisation
        # ---------------------------------------------------------------------
        dist_helper.init_process_group(backend="nccl", timeout_minutes=45)
        self.rank = dist_helper.rank
        self.world_size = dist_helper.world_size
        self.local_rank = dist_helper.local_rank
        self.is_master = dist_helper.is_master

        if dist_helper.device:
            self.config.device = str(dist_helper.device)
            self.device = dist_helper.device
        else:
            self.config.device = self.config.device or "cuda"
            self.device = torch.device(self.config.device)

        tplr.logger.info(f"[Init] device set → {self.device}")

        self.hparams = tplr.load_hparams(
            use_local_run_hparams=cast(bool, self.config.local)
        )

        # Init bittensor objects
        self.wallet = bt.wallet(config=self.config)
        tplr.logger.info("[Init] Bittensor wallet loaded")
        super().__init__()
        
        # Init comms
        self.comms = tplr.comms.Comms(
            wallet=self.wallet,
            save_location="/tmp",
            key_prefix="model",
            config=self.config,
            hparams=self.hparams,
            uid=None,  # UID will be set after comms is initialized
        )

        if self.wallet.hotkey.ss58_address not in self.comms.metagraph.hotkeys:
            tplr.logger.error(
                f"\n\t[bold]The wallet {self.wallet} is not registered on subnet: {self.comms.metagraph.netuid}[/bold]"
            )
            sys.exit()
        self.uid = self.comms.metagraph.hotkeys.index(self.wallet.hotkey.ss58_address)
        self.comms.uid = self.uid

        self.init_model(validator=True, meta=True)
        # Move model from meta to actual device (allocates memory but no initialization)
        self.model = self.model.to_empty(device=str(self.device))
        self.model_initialized = False  # Track if model has actual weights
        self.ckpt = tplr.DCPCheckpointer(
            self.comms, uid=self.uid, version=tplr.__version__
        )
        self.expected_compressed_params = self.get_expected_params()
        self.tokenizer = self.hparams.tokenizer

        # Init compression
        self.transformer = tplr.compress.ChunkingTransformer(
            self.model, target_chunk=self.hparams.target_chunk
        )
        self.compressor = tplr.compress.TopKCompressor(
            use_quantization=True,
            quantization_bins=self.hparams.quantization_bins,
            quantization_range=self.hparams.quantization_range,
        )
        tplr.logger.info("[Init] compression pipeline ready")

        # Init optimizer and momentum
        self.init_optimizers_schedulers()
        
        self.xshapes = {}
        self.totalks = {}
        for n, p in self.model.named_parameters():
            enc = self.transformer.encode(
                torch.empty(p.shape, dtype=torch.float16, device=self.device),
                use_dct=self.hparams.use_dct,
            )
            _, _, xshape, totalk, _ = self.compressor.compress(
                enc,
                self.hparams.topk_compression,
            )
            self.xshapes[n] = xshape
            self.totalks[n] = totalk

        self.bootstrap_version = getattr(self.hparams, "checkpoint_init_version", None)
        tplr.logger.info(
            f"[Miner] code_version={tplr.__version__} "
            f"checkpoint_init_flag={self.bootstrap_version or '<none>'}"
        )

        self.bucket = self.comms.get_own_bucket("gradients", "read")

        # Only master rank tries to commit to avoid multiple attempts
        if self.is_master:
            self.comms.try_commit(self.wallet, self.bucket)

        # Ensure all ranks wait for master to complete commit
        dist_helper.safe_barrier("post_commit", self.local_rank)

         # Init state params
        self.current_block = self.comms.subtensor.block
        self.current_window = int(self.current_block / self.hparams.blocks_per_window)
        tplr.logger.info(
            f"[Init] chain at block {self.current_block}, window {self.current_window}"
        )

        self.start_window = self.current_window  # Record the start window
        self.global_step = 0  # Initialize global_step to zero
        self.comms.current_window = self.current_window
        self.sync_window = self.current_window - self.hparams.validator_offset

        # Init score tracking variables
        self.loss_before_per_batch_own = 0.0
        self.loss_after_per_batch_own = 0.0
        self.loss_before_per_batch_random = 0.0
        self.loss_after_per_batch_random = 0.0
        self.loss_improvement_own = 0.0
        self.loss_improvement_random = 0.0
        self.relative_improvement_own = 0.0
        self.relative_improvement_random = 0.0

        # Initialize peer related attributes
        self.next_peers: list[int] | None = None
        self.next_reserve_peers: list[int] | None = None
        self.peers_update_window = -1

        d = self.device
        total_gradient_num = 10 * 3 + 50
        self.gradient_scores = torch.zeros(total_gradient_num, dtype=torch.float32, device=d)
        self.sync_scores = torch.zeros(total_gradient_num, dtype=torch.float32, device=d)
        self.binary_indicator_scores = torch.zeros(total_gradient_num, dtype=torch.float32, device=d)

        self.outer_steps_per_shard = getattr(self.hparams, "outer_steps_per_shard")
        self.shard_reset_outer_step = getattr(self.hparams, "shard_reset_outer_step", None)
        self.dataset_manager = tplr.sharded_dataset.ShardedDatasetManager(
            sequence_length=self.hparams.sequence_length,
            rank=self.local_rank,  # Use local_rank for proper file operations
            world_size=self.world_size,
            comms=self.comms,
            token_dtype=np.uint32,  # Match preprocessing script dtype
        )

        # Initialize WandB and metrics logger only on the master rank
        if self.is_master:
            try:
                self.wandb = tplr.initialize_wandb(
                    run_prefix="V",
                    uid=self.uid,
                    config=self.config,
                    group="validator",
                    job_type="validation",
                )
                tplr.logger.info("[Init] WandB session started")
            except Exception as e:
                tplr.logger.warning(f"[Init] Failed to initialize WandB: {e}. Continuing without WandB logging.")
                self.wandb = NullMetricsLogger()

            try:
                self.metrics_logger = tplr.metrics.MetricsLogger(
                    prefix="V",
                    uid=self.uid,
                    config=self.config,
                    role="validator",
                    group="validator",
                    job_type="validation",
                )
            except Exception as e:
                tplr.logger.warning(f"[Init] Failed to initialize metrics logger: {e}. Continuing without metrics logging.")
                self.metrics_logger = NullMetricsLogger()
        else:
            self.wandb = NullMetricsLogger()
            self.metrics_logger = NullMetricsLogger()

    def save_gradient_to_disk(self, gradient: dict, gradient_index: int) -> str:
        """Save gradient to disk and return file path"""
        file_path = os.path.join(self.gradient_storage_dir, f"gradient_{gradient_index}.pkl")
        try:
            with open(file_path, 'wb') as f:
                pickle.dump(gradient, f)
            tplr.logger.info(f"Saved gradient to {file_path}")
            return file_path
        except Exception as e:
            tplr.logger.error(f"Error saving gradient to disk: {e}")
            return None

    def load_gradient_from_disk(self, gradient_index: int) -> dict | None:
        """Load gradient from disk"""
        file_path = os.path.join(self.gradient_storage_dir, f"gradient_{gradient_index}.pkl")
        try:
            if os.path.exists(file_path):
                with open(file_path, 'rb') as f:
                    gradient = pickle.load(f)
                tplr.logger.info(f"Loaded gradient from {file_path}")
                return gradient
            else:
                tplr.logger.error(f"Gradient file not found: {file_path}")
                return None
        except Exception as e:
            tplr.logger.error(f"Error loading gradient from disk: {e}")
            return None


    async def run(self):
        # Start background block listener
        self.loop = asyncio.get_running_loop()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=CPU_COUNT)
        self.loop.set_default_executor(self.executor)

        # Use config peers if provided
        if self.config.peers:
            self.comms.peers = self.config.peers

        # Only master fetches commitments and updates peers
        self.comms.commitments = await self.comms.get_commitments()
        tplr.logger.info("Loaded commitments")

        peer_start = tplr.T()
        if self.is_master:
            await tplr.neurons.update_peers(
                instance=self, window=self.current_window, peer_start=peer_start
            )

            start_window = await self.comms.get_start_window()
            tplr.logger.info(f"Using start_window: {start_window}")
            val = -1 if start_window is None else start_window
            tensor = torch.tensor([val], dtype=torch.long, device=self.device)
        else:
            tensor = torch.zeros(1, dtype=torch.long, device=self.device)

        dist_helper.broadcast(tensor, src=0)
        val = tensor.item()
        start_window = None if val == -1 else int(val)
        assert start_window is not None
        self.start_window = start_window

        # Load checkpoint using consolidated logic
        (
            ckpt_ok,
            ckpt_sync_win,
            ckpt_global_step,
            from_bootstrap,
        ) = await tplr.neurons.load_checkpoint_with_fallback(self)

        # If no checkpoint was loaded, initialize model weights now
        if not self.model_initialized:
            tplr.logger.info("No checkpoint loaded, initializing model weights...")
            # Initialize weights in-place on the existing model
            model_factory.initialize_weights_inplace(self.model, self.hparams)
            self.model_initialized = True

        # Handle catch-up and scheduler replay using consolidated logic
        await tplr.neurons.handle_checkpoint_catchup(
            self,
            ckpt_ok,
            ckpt_sync_win,
            ckpt_global_step,
            from_bootstrap,
            aggregator_device="cpu",
        )

        shard_epoch, current_shard = tplr.sharded_dataset.compute_shard_state(
            self.global_step,
            self.outer_steps_per_shard,
            self.shard_reset_outer_step,
        )

        # Initialize datasets (only rank 0 downloads, handled internally by dataset_manager)
        _ = await self.dataset_manager.initialize_datasets(current_shard)

        # Synchronize all ranks after dataset initialization
        dist_helper.safe_barrier("dataset_init_complete", self.local_rank)

        self.set_dataloader(validator=True)

         # Track the current shard to avoid double-swapping at initialization
        last_shard_epoch = shard_epoch
        last_shard = current_shard

        while not self.stop_event.is_set():
            await asyncio.sleep(0)
            # 1. Initialize window and update peers
            window_start = tplr.T()
            # Start the gather in the background:
            step_window = self.current_window
            # global_step will be incremented only when we do an actual outer step
            tplr.logger.info(
                f"\n{'-' * 40} Window: {step_window} (Outer Steps Taken: {self.global_step}) {'-' * 40}"
            )

            peer_start = tplr.T()
            if self.is_master:
                await tplr.neurons.update_peers(
                    instance=self, window=step_window, peer_start=peer_start
                )
            peer_update_time = tplr.T() - peer_start
            tplr.logger.info(f"Peer update time: {peer_update_time:.3f}s")

            # 2. load dataset
            data_start = tplr.T()

            # Update sampler for current window
            self.sampler.set_window_uid(self.uid, step_window)

            # Check if we need to swap dataset based on shard index change
            shard_epoch_check, current_shard_check = (
                tplr.sharded_dataset.compute_shard_state(
                    self.global_step,
                    self.outer_steps_per_shard,
                    self.shard_reset_outer_step,
                )
            )
            if shard_epoch_check != last_shard_epoch:
                tplr.logger.info(
                    f"Resetting shard schedule at outer_step {self.global_step} "
                    f"to shard {current_shard_check}"
                )
                await self.dataset_manager.initialize_datasets(current_shard_check)
                self.set_dataloader()
                dist_helper.safe_barrier("sync_shard_switch", self.local_rank)
                last_shard_epoch = shard_epoch_check
                last_shard = current_shard_check
            elif current_shard_check > last_shard:
                tplr.logger.info(
                    f"Swapping dataset after {self.global_step} outer steps at window {step_window}"
                )
                await self.dataset_manager.swap_datasets()
                self.set_dataloader()
                dist_helper.safe_barrier("sync_shard_switch", self.local_rank)
                last_shard = current_shard_check

            data_loading_time = tplr.T() - data_start
            tplr.logger.info(
                f"{tplr.P(step_window, data_loading_time)} Loaded training data"
            )

            test_uids = [100, 154]

            sync_block = (self.sync_window + 1) * self.hparams.blocks_per_window
            ts_value = self.query_block_timestamp(sync_block)
            if ts_value is None:
                tplr.log_with_context(
                    level="warning",
                    message=f"Could not get timestamp for sync block {sync_block}. Using current time as fall back.",
                    sync_window=self.sync_window,
                    current_window=self.current_window,
                )
                ts_value = time.time()
            time_min = datetime.fromtimestamp(ts_value, tz=timezone.utc)
            time_max = time_min + timedelta(
                seconds=self.hparams.time_window_delta_seconds
            )

            # Log the time window we're using
            tplr.log_with_context(
                level="info",
                message=f"Using time window for gather: {time_min} to {time_max}",
                sync_window=self.sync_window,
                current_window=self.current_window,
            )

            if self.is_master:
                try:
                    gather_result = await self.comms.gather_with_reserve(
                        my_uid=self.uid,
                        gather_uids=self.comms.peers,
                        reserve_uids=self.comms.reserve_peers,
                        window=self.sync_window,
                        key="gradient",
                        timeout=90,
                        device=cast(str, self.device),
                        local=False,
                        totalks=self.totalks,
                        compressor=self.compressor,
                        time_min=time_min,
                        time_max=time_max,
                        expected_compressed_params=self.expected_compressed_params,
                    )
                except Exception as e:
                    gather_result = None

            if self.is_master:
                clip_norm_dict = {}
                if gather_result is not None:
                    clip_norm_dict = self.compute_peer_val_norms(gather_result)

            dist_helper.safe_barrier("post_gather", self.local_rank)

            for i, uid in enumerate(test_uids):
                self.sampler.set_window_uid(uid, self.sync_window + 1)
                loss_before_own, _ = await self.evaluate_model(
                    self.model, self.loader
                )
                random_seed = random.randint(1000, 10000000)
                self.sampler.set_window_uid(random_seed, self.sync_window + 1)
                loss_before_random, _ = await self.evaluate_model(
                    self.model, self.loader
                )
                print(f"Loss before random: {loss_before_random}")

                # Gradient load
                gradient = self.load_gradient_from_disk(i)
                state_dict = gradient["state_dict"]
                clip_norm_dict = self.compute_clip_norm(
                    self.model, gradient["clip_norm_dict"]
                )
                self.update_model_with_gradient(self.model, uid, state_dict, clip_norm_dict)

                self.sampler.set_window_uid(uid, self.sync_window + 1)
                loss_after_own, _ = await self.evaluate_model(
                    self.model, self.loader
                )
                self.sampler.set_window_uid(random_seed, self.sync_window + 1)
                loss_after_random, _ = await self.evaluate_model(
                    self.model, self.loader
                )
                print(f"Loss before: {loss_before_own}, Loss after: {loss_after_own}")
                
                improvement_own = (loss_before_own - loss_after_own) / loss_before_own if loss_before_own > 0 else 0
                improvement_random = (loss_before_random - loss_after_random) / loss_before_random
                print(f"Improvement own: {improvement_own}, Improvement random: {improvement_random}")

                binary_indicator_scores = 1 if improvement_own > improvement_random else -1
                print(f"Binary indicator scores: {binary_indicator_scores}")

                dist_helper.safe_barrier("post_evaluate", self.local_rank)

                torch.cuda.empty_cache()
                
                # 4. Wait for next window
                tplr.logger.info("Wait for next window...")
                await self.wait_until_window(step_window + 1)

    def update_model_with_gradient(
        self,
        model: torch.nn.Module,
        eval_uid: int,
        eval_state_dict: dict,
        clip_norm_dict: dict[str, torch.Tensor],
    ) -> None:
        model.zero_grad()

        clip_norm = True  # Always true in the repo 8/13/2025
        # If all validations pass, apply the gradients

        for n, p in model.named_parameters():
            src_rank = 0
            on_src = self.is_master or not dist_helper.is_distributed()

            full_grad_src = torch.empty(1, dtype=p.dtype, device=p.device)
            has_valid_gradient = True

            # Build the full dense grad on the source rank only (or always in single GPU)
            if on_src:
                idxs_key = n + "idxs"
                vals_key = n + "vals"
                quant_key = n + "quant_params"
                idxs = eval_state_dict.get(idxs_key, None)
                vals = eval_state_dict.get(vals_key, None)
                quant_params = eval_state_dict.get(quant_key, None)

                if clip_norm:
                    if vals is None or quant_params is None:
                        has_valid_gradient = False

                    if has_valid_gradient:
                        # convert to lists since not a list of matrices for dequant
                        vals = [vals]
                        quant_params = [quant_params]

                        vals_f32 = self.compressor.maybe_dequantize_values(
                            vals, quant_params, p.device
                        )
                        vals_f32 = vals_f32[0]  # Get the first (and only) tensor

                        eval_norm = torch.norm(vals_f32, p=2).to(p.device)

                        clip_norm_val = clip_norm_dict.get(vals_key, eval_norm)

                        clip_factor = torch.clamp(
                            clip_norm_val / (eval_norm + 1e-8), max=1
                        )

                        vals = vals_f32 * clip_factor

                if (
                    has_valid_gradient
                    and idxs is not None
                    and vals is not None
                    and quant_params is not None
                ):
                    try:
                        if clip_norm:
                            quant_params = None  # Fast route for decompress

                        # Check if we're in distributed mode
                        # Use empty_like to avoid copying the param; just provide dtype/device/shape
                        ref = torch.empty_like(p, device=self.device, dtype=p.dtype)

                        decompressed = self.compressor.decompress(
                            ref,
                            idxs,
                            vals,
                            self.xshapes[n],
                            self.totalks[n],
                            cast("QuantParamsT | None", quant_params),
                        )

                        full_grad_src = self.transformer.decode(
                            decompressed, use_dct=self.hparams.use_dct
                        )
                        # Single conversion to target dtype+device to avoid extra temporaries
                        full_grad_src = full_grad_src.to(
                            dtype=p.dtype, device=p.device, non_blocking=True
                        )

                        # Free intermediate pieces ASAP
                        del ref, decompressed

                        # Final safety check on the gradient itself
                        if (
                            torch.isnan(full_grad_src).any()
                            or torch.isinf(full_grad_src).any()
                        ):
                            tplr.log_with_context(
                                level="warning",
                                message=f"Decompressed gradient for {n} contains NaN/Inf, skipping peer {eval_uid}",
                                sync_window=self.sync_window,
                                current_window=self.current_window,
                                eval_uid=eval_uid,
                            )
                            del full_grad_src
                            has_valid_gradient = False
                    except Exception as e:
                        tplr.log_with_context(
                            level="error",
                            message=f"Failed to decompress/decode gradient for {n}: {e}",
                            sync_window=self.sync_window,
                            current_window=self.current_window,
                            eval_uid=eval_uid,
                        )
                        has_valid_gradient = False

            # Broadcast gradient validity to all ranks immediately
            valid_tensor = torch.tensor(
                [has_valid_gradient], dtype=torch.bool, device=self.device
            )
            dist_helper.broadcast(valid_tensor, src=0)
            has_valid_gradient = bool(valid_tensor.item())

            # If gradient is invalid, all ranks raise exception together
            if not has_valid_gradient:
                raise ValueError(
                    f"Invalid gradient from peer {eval_uid}: Missing or invalid gradient data for {n}"
                )

            # Distribute gradient for DTensor or apply directly for regular tensors
            if isinstance(p, DT):
                # Ensure full_grad_src has correct dtype on source rank
                if on_src and full_grad_src.dtype != p.dtype:
                    full_grad_src = full_grad_src.to(dtype=p.dtype)

                src_tensor = (
                    full_grad_src
                    if on_src
                    else torch.empty(p.shape, device=p.device, dtype=p.dtype)
                )

                new_grad = distribute_tensor(
                    src_tensor,
                    device_mesh=p.device_mesh,
                    placements=p.placements,
                    src_data_rank=src_rank,
                )
                # master no longer needs the full dense grad
                if on_src:
                    del full_grad_src
                    full_grad_src = None

                # quick sanity (view, no extra big alloc)
                local_view = new_grad.to_local()
                if not torch.isfinite(local_view).all():
                    del new_grad, local_view
                    torch.cuda.empty_cache()
                    # Don't continue here - let the gradient be zero or handle it properly
                    # This prevents rank-specific skipping which causes deadlocks
                    tplr.log_with_context(
                        level="warning",
                        message=f"Non-finite gradient detected for {n}, setting to zero",
                        sync_window=self.sync_window,
                        current_window=self.current_window,
                        eval_uid=eval_uid,
                    )
                    # Skip this parameter update but don't break the loop
                else:
                    # Apply update directly to data
                    p.data.sub_(
                        new_grad,
                        alpha=self.lr * self.hparams.eval_lr_factor,
                    )
                del new_grad, local_view
            else:
                # Single GPU case (non-DTensor)
                if on_src:
                    p.data.sub_(
                        full_grad_src,
                        alpha=self.lr * self.hparams.eval_lr_factor,
                    )
                    del full_grad_src

    def compute_peer_val_norms(
        self,
        gather_result: SimpleNamespace,
    ) -> dict[str, torch.Tensor]:
        # clip_norm is basically always true in the repo 8/13/2025
        # In this case, leave it to refactor later
        clip_norm = True

        clip_norm_dict = {}
        state_dict = gather_result.state_dict
        if not state_dict:
            raise ValueError("Must have gather_result.state_dict to compute norms")

        for n, p in self.model.named_parameters():
            vals_key = n + "vals"
            quant_key = n + "quant_params"

            vals = getattr(state_dict, vals_key, None)
            quant_params = getattr(state_dict, quant_key, None)

            if vals is None:
                continue

            vals_f32 = self.compressor.maybe_dequantize_values(
                vals, quant_params, p.device
            )

            norms = torch.stack([torch.norm(v, p=2) for v in vals_f32]).to(p.device)
            clip_norm_dict[vals_key] = torch.median(norms)

        return clip_norm_dict



if __name__ == "__main__":
    uvloop.install()
    try:
        asyncio.run(MockValidator().main())
    except KeyboardInterrupt:
        pass