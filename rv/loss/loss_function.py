import torch

def rv_loss_func(prediction, target, args):

    if args.value_loss_function == "mse":

        if args.clip_value_loss:
            return (prediction - target) ** 2
        else:
            return torch.mean((prediction - target) ** 2)

    elif args.value_loss_function == "huber":
        
        if args.clip_value_loss:
            return torch.nn.functional.huber_loss(
                prediction, target, reduction='none', delta=1.0
                )
        else:
            return torch.nn.functional.huber_loss(
                prediction, target, reduction='mean', delta=1.0
                )

    elif args.value_loss_function == "l1":
        
        if args.clip_value_loss:
            return torch.abs(prediction - target)
        else:
            return torch.mean(torch.abs(prediction - target))

    elif args.value_loss_function == "cauchy":

        if args.clip_value_loss:
            return cauchy_loss(prediction, target, c=1.25, reduction='none')
        else:
            return cauchy_loss(prediction, target, c=1.25, reduction='mean')

    else:
        raise ValueError(f"Unknown value loss function: {args.value_loss_function}")


def cauchy_loss(input, target, c=1.0, reduction='mean'):

    residual = input - target
    loss = 0.5 * c**2 * torch.log1p((residual / c)**2)

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss
    
