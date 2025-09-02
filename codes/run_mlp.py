from network import Network
from utils import LOG_INFO
from layers import Selu, Swish, Linear, Gelu, Relu, Sigmoid
from loss import MSELoss, SoftmaxCrossEntropyLoss, HingeLoss, FocalLoss
from solve_net import train_net, test_net
from load_data import load_mnist_2d
import wandb
import time

train_data, test_data, train_label, test_label = load_mnist_2d('data')

# Your model defintion here
# You should explore different model architecture
model = Network()
model.add(Linear('fc1', 784, 128, 0.01))
model.add(Gelu('a1'))
model.add(Linear('fc2', 128, 10, 0.01))

loss = HingeLoss(name='loss')

# Training configuration
# You should adjust these hyperparameters
# NOTE: one iteration means model forward-backwards one batch of samples.
#       one epoch means model has gone through all the training samples.
#       'disp_freq' denotes number of iterations in one epoch to display information.

config = {
    'learning_rate': 0.01,
    'weight_decay': 0.0001,
    'momentum': 0.9,
    'batch_size': 100,
    'max_epoch': 100,
    'disp_freq': 50,
    'test_epoch': 5
}
#wandb init
# wandb.init(project="HW1", name="2-Gelu-Hinge", config = config)

# timer start
start_time = time.time()
for epoch in range(config['max_epoch']):
    LOG_INFO('Training @ %d epoch...' % (epoch + 1))
    train_loss, train_accuracy = train_net(model, loss, config, train_data, train_label, config['batch_size'], config['disp_freq'])

    if epoch % config['test_epoch'] == 0:
        LOG_INFO('Testing @ %d epoch...' % (epoch + 1))
        test_loss, test_accuracy = test_net(model, loss, test_data, test_label, config['batch_size'])
    
    # wandb.log({"Train Loss": train_loss, "Train Accuracy": train_accuracy, "Test Loss": test_loss, "Test Accuracy": test_accuracy})
end_time = time.time()
duration = end_time - start_time 
LOG_INFO('Process took %.2f seconds' % (duration))

