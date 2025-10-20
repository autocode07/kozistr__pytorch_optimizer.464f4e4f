from typing import Tuple

import torch

from pytorch_optimizer.base.exception import NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import BETAS, CLOSURE, DEFAULTS, LOSS, PARAMETERS


class QHAdam(BaseOptimizer):
    """Quasi-hyperbolic momentum and Adam for deep learning.

    :param params: PARAMETERS. iterable of parameters to optimize or dicts defining parameter groups.
    :param lr: float. learning rate.
    :param betas: BETAS. coefficients used for computing running averages of gradient and the squared hessian trace.
    :param nus: Tuple[float, float]. immediate discount factors used to estimate the gradient and its square.
    :param weight_decay: float. weight decay (L2 penalty).
    :param weight_decouple: bool. the optimizer uses decoupled weight decay as in AdamW.
    :param fixed_decay: bool. fix weight decay.
    :param eps: float. term added to the denominator to improve numerical stability.
    """

    def __init__(self, params: PARAMETERS, lr: float=0.001, betas: BETAS=(
        0.9, 0.999), nus: Tuple[float, float]=(1.0, 1.0), weight_decay:
        float=0.0, weight_decouple: bool=False, fixed_decay: bool=False,
        eps: float=1e-08, **kwargs):
        """TODO: Implement this function"""
        defaults = {
            'lr': lr,
            'betas': betas,
            'nus': nus,
            'weight_decay': weight_decay,
            'weight_decouple': weight_decouple,
            'fixed_decay': fixed_decay,
            'eps': eps,
        }
        super().__init__(params, defaults)

    def __str__(self) ->str:
        """TODO: Implement this function"""
        return 'QHAdam'

    @torch.no_grad()
    def reset(self):
        """TODO: Implement this function"""
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)

    @torch.no_grad()
    def step(self, closure: CLOSURE=None) ->LOSS:
        """TODO: Implement this function"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise NoSparseGradientError(str(self))

                grad = p.grad
                beta1, beta2 = group['betas']
                nu1, nu2 = group['nus']

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1

                # Apply weight decay
                if group['weight_decay'] != 0:
                    if group['weight_decouple']:
                        # Decoupled weight decay (AdamW style)
                        if group['fixed_decay']:
                            p.mul_(1.0 - group['lr'] * group['weight_decay'])
                        else:
                            p.mul_(1.0 - group['weight_decay'])
                    else:
                        # L2 weight decay
                        grad = grad.add(p, alpha=group['weight_decay'])

                # Update exponential moving averages
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                # Quasi-hyperbolic momentum
                # Interpolate between current gradient and momentum
                momentum_term = nu1 * grad + (1 - nu1) * exp_avg
                
                # Interpolate between current squared gradient and second moment
                second_moment_term = nu2 * (grad * grad) + (1 - nu2) * exp_avg_sq

                # Apply bias correction
                corrected_momentum = momentum_term / bias_correction1
                corrected_second_moment = second_moment_term / bias_correction2

                # Compute step
                denom = corrected_second_moment.sqrt().add_(group['eps'])
                step_size = group['lr'] / bias_correction1

                # Update parameters
                p.addcdiv_(corrected_momentum, denom, value=-step_size)

        return loss
