import os
import math
import torch
import numpy as np
from torch import Tensor, optim
from models import BaseVAE
import pytorch_lightning as pl
from torch.utils.data import DataLoader


class VAEXperiment(pl.LightningModule):

    def __init__(self,
                 vae_model: BaseVAE,
                 params: dict) -> None:
        super(VAEXperiment, self).__init__()

        self.model = vae_model
        self.params = params
        self.curr_device = None
        self.hold_graph = False
        # Check if multiple optimizers will be needed
        self.has_multiple_optimizers = False
        try:
            if self.params.get('LR_2') is not None:
                self.has_multiple_optimizers = True
                # Enable manual optimization for multiple optimizers
                self.automatic_optimization = False
        except:
            pass
        
        try:
            self.hold_graph = self.params['retain_first_backpass']
        except:
            pass
    
    @staticmethod
    def _to_float(value):
        """Convert string numeric values (like '1e-4') to float."""
        if isinstance(value, str):
            try:
                return float(value)
            except (ValueError, TypeError):
                return value
        return value

    def forward(self, input: Tensor, **kwargs) -> Tensor:
        return self.model(input, **kwargs)

    def _compute_gradient_stats(self, model):
        """计算梯度统计信息"""
        grad_stats = {}
        total_norm = 0.0
        param_count = 0
        grad_values = []
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.data.norm(2)
                total_norm += grad_norm.item() ** 2
                param_count += 1
                grad_values.append(param.grad.data.cpu().numpy().flatten())
                
                # 记录每个参数的梯度统计
                grad_stats[f'grad_norm_{name.replace(".", "_")}'] = grad_norm.item()
                grad_stats[f'grad_mean_{name.replace(".", "_")}'] = param.grad.data.mean().item()
                grad_stats[f'grad_std_{name.replace(".", "_")}'] = param.grad.data.std().item()
                grad_stats[f'grad_max_{name.replace(".", "_")}'] = param.grad.data.max().item()
                grad_stats[f'grad_min_{name.replace(".", "_")}'] = param.grad.data.min().item()
        
        if param_count > 0:
            total_norm = total_norm ** (1. / 2)
            if grad_values:
                all_grads = np.concatenate(grad_values)
                grad_stats['grad_total_norm'] = total_norm
                grad_stats['grad_global_mean'] = float(np.mean(all_grads))
                grad_stats['grad_global_std'] = float(np.std(all_grads))
                grad_stats['grad_global_max'] = float(np.max(all_grads))
                grad_stats['grad_global_min'] = float(np.min(all_grads))
        
        return grad_stats
    
    def _compute_param_stats(self, model):
        """计算参数统计信息"""
        param_stats = {}
        param_values = []
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                param_norm = param.data.norm(2)
                param_stats[f'param_norm_{name.replace(".", "_")}'] = param_norm.item()
                param_stats[f'param_mean_{name.replace(".", "_")}'] = param.data.mean().item()
                param_stats[f'param_std_{name.replace(".", "_")}'] = param.data.std().item()
                param_values.append(param.data.cpu().numpy().flatten())
        
        if param_values:
            all_params = np.concatenate(param_values)
            param_stats['param_global_mean'] = float(np.mean(all_params))
            param_stats['param_global_std'] = float(np.std(all_params))
            param_stats['param_global_max'] = float(np.max(all_params))
            param_stats['param_global_min'] = float(np.min(all_params))
        
        return param_stats

    def training_step(self, batch, batch_idx, *args, **kwargs):
        # Handle optimizer_idx if provided (for models with multiple optimizers)
        optimizer_idx = kwargs.get('optimizer_idx', 0) if kwargs else 0
        
        real_img, labels = batch
        self.curr_device = real_img.device

        results = self.forward(real_img, labels = labels)
        
        # 提取中间结果统计信息（mu, log_var等）
        intermediate_stats = {}
        if len(results) >= 4:
            # results通常包含: [recons, input, mu, log_var]
            mu = results[2] if isinstance(results[2], torch.Tensor) else None
            log_var = results[3] if isinstance(results[3], torch.Tensor) else None
            
            if mu is not None:
                intermediate_stats['mu_mean'] = mu.mean().item()
                intermediate_stats['mu_std'] = mu.std().item()
                intermediate_stats['mu_norm'] = mu.norm(2).item()
                intermediate_stats['mu_max'] = mu.max().item()
                intermediate_stats['mu_min'] = mu.min().item()
            
            if log_var is not None:
                intermediate_stats['log_var_mean'] = log_var.mean().item()
                intermediate_stats['log_var_std'] = log_var.std().item()
                intermediate_stats['log_var_norm'] = log_var.norm(2).item()
                intermediate_stats['log_var_max'] = log_var.max().item()
                intermediate_stats['log_var_min'] = log_var.min().item()
                # 计算实际的方差统计
                var = torch.exp(log_var)
                intermediate_stats['var_mean'] = var.mean().item()
                intermediate_stats['var_std'] = var.std().item()
        
        # Prepare kwargs for loss function
        loss_kwargs = {
            'M_N': self._to_float(self.params['kld_weight']),
            'batch_idx': batch_idx,
            'optimizer_idx': optimizer_idx
        }
        
        train_loss = self.model.loss_function(*results, **loss_kwargs)
        
        # 计算额外的损失统计信息
        loss_stats = {}
        for key, val in train_loss.items():
            if isinstance(val, torch.Tensor):
                loss_stats[key] = val.item()
                # 添加损失的统计信息
                if key == 'loss':
                    loss_stats[f'{key}_detached'] = val.detach().item()
        
        # 合并所有统计信息
        loss_stats.update(intermediate_stats)
        
        # 计算参数统计信息（在反向传播之前）
        param_stats = self._compute_param_stats(self.model)
        loss_stats.update(param_stats)
        
        # 记录学习率（同步调试）
        optimizer = self.optimizers()
        loss_stats['lr'] = optimizer.param_groups[0]['lr']

        # Log metrics with both step and epoch aggregation
        self.log_dict(
            loss_stats, 
            on_step=True, 
            on_epoch=True, 
            sync_dist=True,
            prog_bar=False  # 禁用进度条显示，使用普通print输出
        )

        if self.has_multiple_optimizers:
            # Manual optimization for multiple optimizers
            opt = self.optimizers()
            if not isinstance(opt, list):
                opt = [opt]
            
            if optimizer_idx == 0:
                opt[0].zero_grad()
                self.manual_backward(train_loss['loss'])
                
                # 计算梯度统计信息
                grad_stats = self._compute_gradient_stats(self.model)
                self.log_dict(
                    grad_stats,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                    prog_bar=False
                )
                
                opt[0].step()
            elif optimizer_idx == 1 and len(opt) > 1:
                opt[1].zero_grad()
                self.manual_backward(train_loss['loss'])
                
                # 计算梯度统计信息
                grad_stats = self._compute_gradient_stats(self.model)
                self.log_dict(
                    {f'opt2_{k}': v for k, v in grad_stats.items()},
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                    prog_bar=False
                )
                
                opt[1].step()
            
            return None
        else:
            return train_loss['loss']

    def validation_step(self, batch, batch_idx, *args, **kwargs):
        # Handle optimizer_idx if provided (for models with multiple optimizers)
        optimizer_idx = kwargs.get('optimizer_idx', 0) if kwargs else 0
        
        real_img, labels = batch
        self.curr_device = real_img.device

        results = self.forward(real_img, labels = labels)
        
        # Prepare kwargs for loss function
        loss_kwargs = {
            'M_N': 1.0,
            'batch_idx': batch_idx,
            'optimizer_idx': optimizer_idx
        }
        
        val_loss = self.model.loss_function(*results, **loss_kwargs)
        
        # 计算参数统计信息（验证时也记录参数状态）
        param_stats = self._compute_param_stats(self.model)
        val_metrics = {f"val_{key}": val.item() for key, val in val_loss.items()}
        val_metrics.update({f"val_{k}": v for k, v in param_stats.items()})
        
        # 记录学习率（验证时也记录，便于调试）
        optimizer = self.optimizers()
        val_metrics['val_lr'] = optimizer.param_groups[0]['lr']

        # Log validation metrics with both step and epoch aggregation
        self.log_dict(
            val_metrics, 
            on_step=False,  # 验证时通常只在epoch级别记录
            on_epoch=True, 
            sync_dist=True,
            prog_bar=False  # 禁用进度条显示，使用普通print输出
        )

        
    def _get_metric_value(self, metrics_dict, key):
        """从metrics字典中安全获取值"""
        val = metrics_dict.get(key)
        if val is not None:
            return val.item() if hasattr(val, 'item') else float(val)
        return None
    
    def on_train_epoch_end(self) -> None:
        """在每个训练epoch结束时打印训练损失和梯度统计"""
        # 从logged_metrics获取当前epoch的平均损失（PyTorch Lightning会自动聚合）
        logged_metrics = self.trainer.logged_metrics
        callback_metrics = self.trainer.callback_metrics
        
        # 合并metrics
        all_metrics = {**callback_metrics, **logged_metrics}
        
        # 获取损失信息
        avg_loss = self._get_metric_value(all_metrics, 'loss')
        avg_recons_loss = self._get_metric_value(all_metrics, 'Reconstruction_Loss')
        avg_kld = self._get_metric_value(all_metrics, 'KLD')
        
        # 获取梯度统计信息
        grad_total_norm = self._get_metric_value(all_metrics, 'grad_total_norm')
        grad_global_mean = self._get_metric_value(all_metrics, 'grad_global_mean')
        grad_global_std = self._get_metric_value(all_metrics, 'grad_global_std')
        grad_global_max = self._get_metric_value(all_metrics, 'grad_global_max')
        grad_global_min = self._get_metric_value(all_metrics, 'grad_global_min')
        
        # 获取参数统计信息
        param_global_mean = self._get_metric_value(all_metrics, 'param_global_mean')
        param_global_std = self._get_metric_value(all_metrics, 'param_global_std')
        param_global_max = self._get_metric_value(all_metrics, 'param_global_max')
        param_global_min = self._get_metric_value(all_metrics, 'param_global_min')
        
        # 获取学习率（优先从metrics获取，确保同步）
        lr = self._get_metric_value(all_metrics, 'lr')
        if lr is None:
            optimizer = self.optimizers()
            lr = optimizer.param_groups[0]['lr']
        
        if avg_loss is not None:
            print("")
            print("=" * 80)
            print(f"Epoch {self.current_epoch} - Training Summary")
            print("=" * 80)
            
            # 损失信息
            print("\n[Loss Information]")
            print(f"  Total Loss: {avg_loss:.6f}")
            if avg_recons_loss is not None:
                print(f"  Reconstruction Loss: {avg_recons_loss:.6f}")
            if avg_kld is not None:
                print(f"  KLD: {avg_kld:.6f}")
            
            # 中间结果统计（mu, log_var等）
            mu_mean = self._get_metric_value(all_metrics, 'mu_mean')
            mu_std = self._get_metric_value(all_metrics, 'mu_std')
            log_var_mean = self._get_metric_value(all_metrics, 'log_var_mean')
            var_mean = self._get_metric_value(all_metrics, 'var_mean')
            
            if mu_mean is not None:
                print("\n[Latent Space Statistics]")
                print(f"  Mu Mean: {mu_mean:.6e}")
                if mu_std is not None:
                    print(f"  Mu Std: {mu_std:.6e}")
                if log_var_mean is not None:
                    print(f"  Log Var Mean: {log_var_mean:.6e}")
                if var_mean is not None:
                    print(f"  Var Mean: {var_mean:.6e}")
            
            # 梯度统计信息
            if grad_total_norm is not None:
                print("\n[Gradient Statistics]")
                print(f"  Total Gradient Norm: {grad_total_norm:.6f}")
                if grad_global_mean is not None:
                    print(f"  Global Gradient Mean: {grad_global_mean:.6e}")
                if grad_global_std is not None:
                    print(f"  Global Gradient Std: {grad_global_std:.6e}")
                if grad_global_max is not None:
                    print(f"  Global Gradient Max: {grad_global_max:.6e}")
                if grad_global_min is not None:
                    print(f"  Global Gradient Min: {grad_global_min:.6e}")
            
            # 参数统计信息
            if param_global_mean is not None:
                print("\n[Parameter Statistics]")
                print(f"  Global Parameter Mean: {param_global_mean:.6e}")
                if param_global_std is not None:
                    print(f"  Global Parameter Std: {param_global_std:.6e}")
                if param_global_max is not None:
                    print(f"  Global Parameter Max: {param_global_max:.6e}")
                if param_global_min is not None:
                    print(f"  Global Parameter Min: {param_global_min:.6e}")
            
            # 学习率信息
            if lr is not None:
                print("\n[Learning Rate]")
                print(f"  LR: {lr:.6e}")
            
            # 模型特定参数（如BetaVAE的beta和gamma）
            if hasattr(self.model, 'beta'):
                print("\n[Model Hyperparameters]")
                print(f"  Beta: {self.model.beta}")
                if hasattr(self.model, 'gamma'):
                    print(f"  Gamma: {self.model.gamma}")
                if hasattr(self.model, 'num_iter'):
                    print(f"  Training Iterations: {self.model.num_iter}")
            
            # 打印主要参数的梯度统计（前10个）
            print("\n[Top Parameter Gradients]")
            grad_keys = [k for k in all_metrics.keys() if k.startswith('grad_norm_')]
            grad_items = [(k, self._get_metric_value(all_metrics, k)) for k in grad_keys]
            grad_items = [(k, v) for k, v in grad_items if v is not None]
            grad_items.sort(key=lambda x: x[1], reverse=True)
            
            for i, (key, val) in enumerate(grad_items[:10]):
                param_name = key.replace('grad_norm_', '').replace('_', '.')
                print(f"  {param_name}: {val:.6e}")
            
            # 打印主要参数的权重统计（前10个）
            print("\n[Top Parameter Weights]")
            param_keys = [k for k in all_metrics.keys() if k.startswith('param_norm_')]
            param_items = [(k, self._get_metric_value(all_metrics, k)) for k in param_keys]
            param_items = [(k, v) for k, v in param_items if v is not None]
            param_items.sort(key=lambda x: x[1], reverse=True)
            
            for i, (key, val) in enumerate(param_items[:10]):
                param_name = key.replace('param_norm_', '').replace('_', '.')
                print(f"  {param_name}: {val:.6e}")
            
            print("=" * 80)
            print("")
    
    def on_validation_epoch_end(self) -> None:
        """在每个验证epoch结束时打印验证损失和参数统计"""
        # 从logged_metrics获取当前epoch的平均验证损失
        logged_metrics = self.trainer.logged_metrics
        callback_metrics = self.trainer.callback_metrics
        
        # 合并metrics
        all_metrics = {**callback_metrics, **logged_metrics}
        
        avg_val_loss = self._get_metric_value(all_metrics, 'val_loss')
        avg_val_recons_loss = self._get_metric_value(all_metrics, 'val_Reconstruction_Loss')
        avg_val_kld = self._get_metric_value(all_metrics, 'val_KLD')
        
        # 获取参数统计信息（验证时也记录参数状态）
        param_global_mean = self._get_metric_value(all_metrics, 'param_global_mean')
        param_global_std = self._get_metric_value(all_metrics, 'param_global_std')
        param_global_max = self._get_metric_value(all_metrics, 'param_global_max')
        param_global_min = self._get_metric_value(all_metrics, 'param_global_min')
        
        # 获取学习率（从metrics获取，确保同步）
        val_lr = self._get_metric_value(all_metrics, 'val_lr')
        if val_lr is None:
            optimizer = self.optimizers()
            val_lr = optimizer.param_groups[0]['lr']
        
        if avg_val_loss is not None:
            print("")
            print("=" * 80)
            print(f"Epoch {self.current_epoch} - Validation Summary")
            print("=" * 80)
            
            # 损失信息
            print("\n[Validation Loss Information]")
            print(f"  Total Loss: {avg_val_loss:.6f}")
            if avg_val_recons_loss is not None:
                print(f"  Reconstruction Loss: {avg_val_recons_loss:.6f}")
            if avg_val_kld is not None:
                print(f"  KLD: {avg_val_kld:.6f}")
            
            # 参数统计信息（从val_前缀的metrics中获取）
            val_param_mean = self._get_metric_value(all_metrics, 'val_param_global_mean')
            val_param_std = self._get_metric_value(all_metrics, 'val_param_global_std')
            val_param_max = self._get_metric_value(all_metrics, 'val_param_global_max')
            val_param_min = self._get_metric_value(all_metrics, 'val_param_global_min')
            
            if val_param_mean is not None:
                print("\n[Parameter Statistics]")
                print(f"  Global Parameter Mean: {val_param_mean:.6e}")
                if val_param_std is not None:
                    print(f"  Global Parameter Std: {val_param_std:.6e}")
                if val_param_max is not None:
                    print(f"  Global Parameter Max: {val_param_max:.6e}")
            if val_param_min is not None:
                print(f"  Global Parameter Min: {val_param_min:.6e}")
            
            # 学习率信息（验证时也显示）
            if val_lr is not None:
                print("\n[Learning Rate]")
                print(f"  LR: {val_lr:.6e}")
            
            print("=" * 80)
            print("")
    
    def on_after_backward(self) -> None:
        """在反向传播之后记录梯度统计信息"""
        if not self.has_multiple_optimizers:
            # 只在自动优化模式下记录（手动优化模式已在training_step中记录）
            grad_stats = self._compute_gradient_stats(self.model)
            if grad_stats:
                self.log_dict(
                    grad_stats,
                    on_step=True,
                    on_epoch=True,
                    sync_dist=True,
                    prog_bar=False
                )
    
    def on_validation_end(self) -> None:
        self.sample_hidden_states()
        
    def sample_hidden_states(self):
        """
        Sample and save hidden states statistics instead of images.
        Since hidden states are 1D feature vectors, we save statistics instead.
        """
        try:
            # Get sample reconstruction
            test_input, test_label = next(iter(self.trainer.datamodule.test_dataloader()))
            test_input = test_input.to(self.curr_device)
            test_label = test_label.to(self.curr_device)

            recons = self.model.generate(test_input, labels=test_label)
            
            # Calculate reconstruction statistics
            mse = torch.mean((recons - test_input) ** 2, dim=1)
            mae = torch.mean(torch.abs(recons - test_input), dim=1)
            
            # Save statistics to file
            stats_dir = os.path.join(self.logger.log_dir, "Reconstructions")
            os.makedirs(stats_dir, exist_ok=True)
            
            stats_file = os.path.join(stats_dir, f"recons_stats_{self.logger.name}_Epoch_{self.current_epoch}.txt")
            with open(stats_file, 'w') as f:
                f.write(f"Reconstruction Statistics - Epoch {self.current_epoch}\n")
                f.write("=" * 50 + "\n")
                f.write(f"Mean MSE: {mse.mean().item():.6f}\n")
                f.write(f"Std MSE: {mse.std().item():.6f}\n")
                f.write(f"Mean MAE: {mae.mean().item():.6f}\n")
                f.write(f"Std MAE: {mae.std().item():.6f}\n")
                f.write(f"Input mean: {test_input.mean().item():.6f}\n")
                f.write(f"Input std: {test_input.std().item():.6f}\n")
                f.write(f"Reconstruction mean: {recons.mean().item():.6f}\n")
                f.write(f"Reconstruction std: {recons.std().item():.6f}\n")
            
            # Save sample hidden states as numpy arrays for inspection
            samples_dir = os.path.join(self.logger.log_dir, "Samples")
            os.makedirs(samples_dir, exist_ok=True)
            
            try:
                # Sample from latent space
                num_samples = min(10, test_input.shape[0])  # Sample a few examples
                samples = self.model.sample(num_samples, self.curr_device, labels=test_label)
                
                # Save samples as numpy array
                samples_file = os.path.join(samples_dir, f"samples_{self.logger.name}_Epoch_{self.current_epoch}.npy")
                np.save(samples_file, samples.cpu().detach().numpy())
                
                # Save a few reconstructed examples
                recons_file = os.path.join(samples_dir, f"recons_{self.logger.name}_Epoch_{self.current_epoch}.npy")
                np.save(recons_file, recons[:num_samples].cpu().detach().numpy())
                
            except Exception as e:
                # If sampling fails, just log it
                print(f"Warning: Could not save samples: {e}")
        except Exception as e:
            # If anything fails, just skip visualization
            print(f"Warning: Could not generate hidden states visualization: {e}")
            pass

    def configure_optimizers(self):

        optims = []
        scheds = []

        # Convert string numeric values to float (handles YAML parsing of '1e-4' as string)
        lr = self._to_float(self.params['LR'])
        weight_decay = self._to_float(self.params['weight_decay'])

        optimizer = optim.Adam(self.model.parameters(),
                               lr=lr,
                               weight_decay=weight_decay)
        optims.append(optimizer)
        # Check if more than 1 optimizer is required (Used for adversarial training)
        try:
            if self.params['LR_2'] is not None:
                lr_2 = self._to_float(self.params['LR_2'])
                optimizer2 = optim.Adam(getattr(self.model,self.params['submodel']).parameters(),
                                        lr=lr_2)
                optims.append(optimizer2)
                self.has_multiple_optimizers = True
                # Enable manual optimization for multiple optimizers
                self.automatic_optimization = False
        except:
            pass

        try:
            if self.params['scheduler_gamma'] is not None:
                scheduler_gamma = self._to_float(self.params['scheduler_gamma'])
                scheduler = optim.lr_scheduler.ExponentialLR(optims[0],
                                                             gamma=scheduler_gamma)
                scheds.append(scheduler)

                # Check if another scheduler is required for the second optimizer
                try:
                    if self.params['scheduler_gamma_2'] is not None:
                        scheduler_gamma_2 = self._to_float(self.params['scheduler_gamma_2'])
                        scheduler2 = optim.lr_scheduler.ExponentialLR(optims[1],
                                                                      gamma=scheduler_gamma_2)
                        scheds.append(scheduler2)
                except:
                    pass
                return optims, scheds
        except:
            return optims
