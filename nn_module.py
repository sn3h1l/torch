import torch 
from torch import nn
from torchinfo import summary

class Network(nn.Module):
    
    def __init__(self, num_features):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Linear(num_features,1), #input to h1
            nn.Sigmoid() #h1 to output
        )

    def forward(self, input_tensor):
        y_pred=self.layers(input_tensor)
        return y_pred
    

X_train_tensor=torch.randn(100,15).float() # 100 samples, 15 features
y_train_tensor=torch.randint(0,2,(100,)).float() # 100 samples, binary
# y_train_tensor=y_train_tensor.float()
epochs=10
learning_rate=0.1

#Loss_function
loss_function=nn.BCELoss()

print("Shape : ",X_train_tensor.shape[1])

model=Network(X_train_tensor.shape[1]) # no of columns/features in input data
# print(summary(model,input_size=(1,15)))

optimizer=torch.optim.SGD(model.parameters(),lr=learning_rate)


#Training loop
for epoch in range(epochs):

  # forward pass
  y_pred = model(X_train_tensor)

  loss = loss_function(y_pred, y_train_tensor.view(-1,1))

  # clear gradients -> optimal approach is clearing gradients before backward pass
  optimizer.zero_grad()

  # backward pass -> autograd computes the gradients directly through DCG
  loss.backward()

  # parameters update -> updating weights and biases using gradients computed in backward pass
  optimizer.step() 

  print(f'Epoch: {epoch + 1}, Loss: {loss.item()}')

# Inferencing

X_test_tensor=torch.randn(20,15).float() # 20 samples, 15 features  
y_test_tensor=torch.randint(0,2,(20,)).float() # 20 samples, binary

with torch.no_grad():
  y_pred = model.forward(X_test_tensor)
  y_pred = (y_pred > 0.5).float()
  accuracy = (y_pred == y_test_tensor).float().mean()
  print(f'Accuracy: {accuracy.item()}')



print(X_test_tensor[0])