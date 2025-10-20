import torch

from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import CLOSURE, DEFAULTS, LOSS, PARAMETERS


@torch.no_grad()
def reduce_max_except_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    r"""Perform reduce-max along all dimensions except the given dim.

    :param x: torch.Tensor. tensor to reduce-max.
    :param dim: int. dimension to exclude.
    """
    rank: int = len(x.shape)
    if rank == 0:
        return x

    if dim >= rank:
        raise ValueError(f'[-] given dim is bigger than rank. {dim} >= {rank}')

    for d in range(rank):
        if d != dim:
            x = x.max(dim=d, keepdim=True).values
    return x


class SM3(BaseOptimizer):
    """Memory-Efficient Adaptive Optimization.

    :param params: PARAMETERS. iterable of parameters to optimize or dicts defining parameter groups.
    :param lr: float. learning rate.
    :param momentum: float. coefficient used to scale prior updates before adding. This drastically increases
        memory usage if `momentum > 0.0`. This is ignored if the parameter's gradient is sparse.
    :param beta: float. coefficient used for exponential moving averages.
    :param eps: float. term added to the denominator to improve numerical stability.
    """

    def __init__(self, params: PARAMETERS, lr: float=0.1, momentum: float=
        0.0, beta: float=0.0, eps: float=1e-30, **kwargs):
        """TODO: Implement this function"""
        if lr <= 0.0:
            raise ValueError(f'Invalid learning rate: {lr}')
        if eps < 0.0:
            raise ValueError(f'Invalid epsilon value: {eps}')
        if momentum < 0.0:
            raise ValueError(f'Invalid momentum value: {momentum}')
        if not 0.0 <= beta < 1.0:
            raise ValueError(f'Invalid beta parameter: {beta}')

        defaults = {'lr': lr, 'momentum': momentum, 'beta': beta, 'eps': eps}
        super().__init__(params, defaults)

    def __str__(self) ->str:
        """TODO: Implement this function"""
        return 'SM3'

    @torch.no_grad()
    def reset(self):
        """TODO: Implement this function"""
        for group in self.param_groups:
            for p in group['params']:
                state = self.state[p]
                state.clear()

    @staticmethod
    def make_sparse(grad: torch.Tensor, values: torch.Tensor) ->torch.Tensor:
        """TODO: Implement this function"""
        if not grad.is_sparse:
            return values
        
        indices = grad.indices()
        return torch.sparse_coo_tensor(indices, values, grad.shape, device=grad.device, dtype=values.dtype)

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

                grad = p.grad
                if grad.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.float()

                state = self.state[p]
                beta = group['beta']
                momentum = group['momentum']
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    if grad.is_sparse:
                        state['accumulator'] = torch.zeros_like(p.data)
                    else:
                        # For dense tensors, create one accumulator per dimension
                        rank = len(p.shape)
                        state['accumulator'] = []
                        for i in range(rank):
                            acc_shape = [1] * rank
                            acc_shape[i] = p.shape[i]
                            state['accumulator'].append(torch.zeros(acc_shape, dtype=p.dtype, device=p.device))
                    
                    if momentum > 0.0:
                        state['momentum_buffer'] = torch.zeros_like(p.data)

                state['step'] += 1

                if grad.is_sparse:
                    # For sparse gradients
                    grad_val = grad.coalesce().values()
                    grad_indices = grad.coalesce().indices()
                    
                    # Update accumulator
                    grad_squared = grad_val.pow(2)
                    if beta > 0:
                        state['accumulator'].index_add_(0, grad_indices[0], grad_squared)
                        state['accumulator'].mul_(beta)
                    else:
                        state['accumulator'].index_add_(0, grad_indices[0], grad_squared)
                    
                    # Compute update
                    v = state['accumulator'].index_select(0, grad_indices[0])
                    update = grad_val / (v.sqrt() + group['eps'])
                    
                    # Apply sparse update
                    update_sparse = self.make_sparse(grad, update)
                    p.data.add_(update_sparse, alpha=-group['lr'])
                    
                else:
                    # For dense gradients
                    rank = len(p.shape)
                    
                    if rank == 0:
                        # Scalar case
                        if beta > 0:
                            state['accumulator'][0] = beta * state['accumulator'][0] + grad.pow(2)
                        else:
                            state['accumulator'][0] += grad.pow(2)
                        v = state['accumulator'][0]
                    else:
                        # Multi-dimensional case
                        for i in range(rank):
                            grad_i = reduce_max_except_dim(grad.pow(2), i)
                            if beta > 0:
                                state['accumulator'][i] = beta * state['accumulator'][i] + grad_i
                            else:
                                state['accumulator'][i] += grad_i
                        
                        # Compute the preconditioner
                        v = state['accumulator'][0].clone()
                        for i in range(1, rank):
                            v = torch.maximum(v, state['accumulator'][i])
                    
                    update = grad / (v.sqrt() + group['eps'])
                    
                    if momentum > 0.0:
                        buf = state['momentum_buffer']
                        buf.mul_(momentum).add_(update)
                        update = buf
                    
                    p.data.add_(update, alpha=-group['lr'])

        return loss
