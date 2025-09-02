from __future__ import division
import numpy as np


class MSELoss(object):
    def __init__(self, name):
        self.name = name

    def forward(self, input, target):
        # TODO START
        '''Your codes here'''
        return 0.5 * np.mean(np.sum((input - target) ** 2, axis=1))
        # TODO END

    def backward(self, input, target):
		# TODO START
        '''Your codes here'''
        grad_input = 2 * (input - target) / input.size
        return grad_input
		# TODO END


class SoftmaxCrossEntropyLoss(object):
    def __init__(self, name, threshold=1e-10):
        self.name = name
        self.threshold = threshold

    def forward(self, input, target):
        # TODO START
        '''Your codes here'''
        exps = np.exp(input - input.max(axis=1, keepdims=True))
        exps /= exps.sum(axis=1, keepdims=True)
        exps = np.clip(exps, self.threshold, 1 - self.threshold)
        self.probabilities = exps
        log_values = np.log(self.probabilities)
        cross_entropy = -(log_values * target).sum(axis=1)
        return cross_entropy.mean()
        # TODO END

    def backward(self, input, target):
        # TODO START
        '''Your codes here'''
        return (self.probabilities - target) / input.shape[0]
        # TODO END


class HingeLoss(object):
    def __init__(self, name, margin=5):
        self.name = name
        self.margin = margin

    def forward(self, input, target):
        # TODO START 
        '''Your codes here'''
        labels = np.argmax(target, axis=1)
        correct_class_scores = np.take_along_axis(input, labels[:, None], axis=1).squeeze()
        margins = np.maximum(0, input - correct_class_scores[:, None] + self.margin)
        margins[np.arange(len(margins)), labels] = 0
        loss = margins.sum(axis=1).mean()
        return loss
        # TODO END

    def backward(self, input, target):
        # TODO START
        '''Your codes here'''
        labels = np.argmax(target, axis=1)
        correct_class_scores = np.take_along_axis(input, labels[:, None], axis=1).squeeze()
        margins = np.maximum(0, input - correct_class_scores[:, None] + self.margin)
        binary_mask = margins > 0
        grad = np.zeros_like(input)
        grad[binary_mask] = 1
        row_sum = binary_mask.sum(axis=1)
        grad[np.arange(input.shape[0]), labels] -= row_sum
        grad /= input.shape[0]
        return grad
        # TODO END

# Bonus
class FocalLoss(object):
    def __init__(self, name, alpha=None, gamma=2.0):
        self.name = name
        if alpha is None:
            self.alpha = [0.1 for _ in range(10)]
        self.gamma = gamma

    def forward(self, input, target):
        # TODO START
        '''Your codes here'''
        pass
        # TODO END

    def backward(self, input, target):
        # TODO START
        '''Your codes here'''
        pass
        # TODO END
