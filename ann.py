import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

#datapreparation
dataset=pd.read_csv('fmnist_small.csv')
X=dataset.iloc[:,1:].values
y=dataset.iloc[:,0].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


#Scaling
X_train=X_train/255.0
X_test=X_test/255.0

class Custom_Dataset(Dataset): #for implementing dataloader , and this need 3 functions to be defined
    def __init__(self, X, y):
        self.features = torch.tensor(X, dtype=torch.float32)
        self.labels = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

train_loader=DataLoader(Custom_Dataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader=DataLoader(Custom_Dataset(X_test,y_test), batch_size=32, shuffle=False)

#model 
class MyModel(nn.Module): #for implementation have to inherit nn.Module and implement these 2 functions by default
    def __init__(self, num_features):
        super(MyModel, self).__init__()
        self.model=nn.Sequential(
            nn.Linear(num_features,128),
            nn.ReLU(),
            nn.Linear(128,10),
            nn.ReLU()
        )
    
    def forward(self, features):
        return self.model(features)

#hyperparameters
num_features=X_train.shape[1]
learning_rate=0.1
num_epochs=100

model=MyModel(num_features)
loss_function=nn.CrossEntropyLoss()
optimizer=optim.SGD(model.parameters(),lr=learning_rate)

for epoch in range(num_epochs):
    epoch_loss=0.0
    for train_features, train_labels in train_loader:
        
        y_pred=model(train_features)#hypothesis 

        loss=loss_function(y_pred,train_labels) #includes the sigmoid function internally
        epoch_loss+=loss.item()
        optimizer.zero_grad() #setting all gradients to zero before backward pass
        loss.backward() #backpropagation to compute gradients
        optimizer.step() #upating parameters using computed gradients
    print(f'Epoch: {epoch + 1}, Loss: {epoch_loss/len(train_loader)}')

model.eval() #setting the model to evaluation mode 

with torch.no_grad(): #disabling gradient calculation for inference
    correct=0
    total=0
    for test_features, test_labels in test_loader:
        y_pred=model(test_features)
        _, predicted=torch.max(y_pred.data,1) #getting the index of max log-probability
        total+=test_labels.size(0)
        correct+=(predicted==test_labels).sum().item()
    
    print(f'Accuracy: {100 * correct / total}%')