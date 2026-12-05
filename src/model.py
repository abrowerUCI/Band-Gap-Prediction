import torch.nn as nn

class ShallowNN(nn.Module):
    def __init__(self, input_size, hidden1_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1_size), # to first hidden layer
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(hidden1_size, output_size), # to second hidden layer
        )
    def forward(self, x):
        step = self.network(x)
        return step
class DeepNN(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, hidden3_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1_size), # to first hidden layer
            nn.ReLU(),
            nn.Linear(hidden1_size, hidden2_size), # to second hidden layer
            nn.ReLU(),
            nn.Linear(hidden2_size, hidden3_size), # to second hidden layer
            nn.ReLU(),
            nn.Linear(hidden3_size, output_size) # to output layer
        )
    def forward(self, x):
        step = self.network(x)
        return step

class t_DeepNN(nn.Module):
    def __init__(self, input_size, hidden1_size, hidden2_size, hidden3_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden1_size), # to first hidden layer
            nn.ReLU(),
            nn.Linear(hidden1_size, hidden2_size), # to second hidden layer
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden2_size, hidden3_size), # to second hidden layer
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(hidden3_size, output_size) # to output layer
        )
    def forward(self, x):
        step = self.network(x)
        return step