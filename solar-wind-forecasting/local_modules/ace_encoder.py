from torch import nn

class AceEncoder(nn.Module):

    def __init__(self, n_features, embedding_size=32, hidden_size=100):
        super().__init__()
        self.feature_cnn = nn.Sequential(nn.Conv2d(in_channels=1, out_channels=embedding_size, kernel_size=(1, n_features)), nn.ReLU())
        self.lstm = nn.LSTM(input_size=embedding_size, hidden_size=hidden_size, batch_first=True, bidirectional=True)

    def forward(self, ace_history):
        x = ace_history.unsqueeze(1)
        x = self.feature_cnn(x)
        sequence = x.squeeze(-1).transpose(1, 2)
        _, (h_n, _) = self.lstm(sequence)
        batch = ace_history.shape[0]
        return h_n.transpose(0, 1).reshape(batch, -1)
