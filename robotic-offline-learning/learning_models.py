import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import math

class FullyConnectedModel(nn.Module):
    def __init__(self, layerSizes, outScale=None):
        super(FullyConnectedModel, self).__init__()
        self.h = layerSizes
        self.L = len(self.h)-1
        self.outScale = outScale

        self.fc = nn.ModuleList()
        for l in range(self.L):
            self.fc += [nn.Linear(self.h[l], self.h[l+1])]

    def forward(self, x):
        for l in range(self.L-1):
            x = F.leaky_relu(self.fc[l](x))
        x = self.fc[self.L-1](x)

        if self.outScale is None:
            return x
        else:
            return self.outScale * x
    
    def predict(self, X):
        # X = torch.FloatTensor(X)
        return self.forward(X).detach().cpu().numpy()

    def predictWithJacobian(self, X):
        X = torch.tensor(X, dtype=torch.float32)
        J = torch.autograd.functional.jacobian(self, X)
        J = torch.diagonal(J, dim1=0, dim2=2) #(output_dim, input_dim, batch_size)
        J = J.permute(2, 0, 1) #(batch_size, output_dim, input_dim)
        return self.forward(X).detach().numpy(), J.detach().numpy()
    
    def freeze(self, freeze=True):
        for param in self.parameters():
            param.requires_grad = (not freeze)

class Learner:
    def __init__(self, model, learning_rate, weight_decay=0.0):
        self.model = model
        self.loss = nn.MSELoss()
        # self.loss = nn.SmoothL1Loss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay)

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)

        self.epoch = 0
        self.trained_data = 0
        self.writer = SummaryWriter()

    def set_data(self, X, Y, batch_size = 256):
        X = torch.FloatTensor(X).to(self.device)
        Y = torch.FloatTensor(Y).to(self.device)
        self.dataset = TensorDataset(X,Y)
        self.dataloader = DataLoader(self.dataset, batch_size=batch_size, shuffle=True)

    def train(self, n_epochs=10, info=''):
        loss_avg = 0
        n_batches = 0

        for self.epoch in range(n_epochs):
            for i, data in enumerate(self.dataloader, 0):
                X, Y = data
                batch_size = X.shape[0]

                # forward
                y_pred = self.model(X)
                
                # loss
                loss = self.loss(y_pred, Y)
                loss_avg += loss.item()

                # backward
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_value_(self.model.parameters(), 100)
                self.optimizer.step()

                n_batches += 1

        loss_avg /= n_batches

        self.trained_data += n_batches * batch_size
        n_data = self.dataset.__len__()
        self.epoch = self.trained_data/n_data

        # loss_eval = self.evaluate(info)

        self.writer.add_scalar("loss", loss_avg, self.epoch)
        self.writer.flush()

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'{info} {self.loss}: {loss_avg:9.4f} (sqrt: {math.sqrt(loss_avg):9.4f}, epoch: {self.epoch:4.0f}, data size: {n_data}, #params: {n_params})')


    def evaluate(self, info):
        X, Y = self.dataset[:]
        Y_pred = self.model(X)
        if self.loss is not None:
            loss = torch.sum(self.loss(Y_pred, Y), axis=-1)
        else:
            loss = torch.sum(Y_pred, axis=-1)
        loss = torch.sum(loss) / X.shape[0]

        self.writer.add_scalar("loss_eval", loss.item(), self.epoch)

        return loss.item()

    # def save(self):
        # torch.save(self.model.state_dict(), 'model.torch')

    # def load(self):
    #     self.scoreModel = ScoreModel(self.layerSizes)
    #     self.scoreModel.load_state_dict(torch.load('model.torch'))
