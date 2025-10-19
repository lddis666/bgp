import torch.nn as nn
import torch
import torch.nn.functional as F

class TransformerEncoder(nn.Module):
    def __init__(self, embedding_dim, n_layers=3, n_heads=3, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=n_heads, dim_feedforward=embedding_dim, dropout=dropout),
            num_layers=n_layers)
        self.fc = nn.Linear(embedding_dim, 2)
        self.INPUT_SIZE = embedding_dim
    def forward(self, embedded):
        embedded = embedded.permute(1,0,2)
        encoded = self.encoder(embedded)
        encoded = encoded.permute(1,0,2)
        fc_input = torch.mean(encoded,dim = 1)
        out = self.fc(fc_input)
        return out
 
class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=2,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.avgPool = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.avgPool(x)
        x = x.transpose(1,2)
        return x

# BGP-Sherlock
class TransformerClassifierBlock(nn.Module):
    def __init__(self,  hidden_size, num_layers=2, num_heads=3, output_size=2, dropout=0.1):
        super(TransformerClassifierBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim=hidden_size, num_heads=num_heads,batch_first=True)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(dropout)
        self.conv = ConvLayer(hidden_size)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)    
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        ff_output = self.conv(x)
        # ff_output = self.feedforward(x)
        # x = x + self.dropout(ff_output)
        # x = self.norm2(x)
        return x,torch.mean(ff_output, dim=1)


class BGP_Sherlock(nn.Module):
    def __init__(self, WINDOW_SIZE,embed_size,num_layers,Multi_Classification = False):
        super(BGP_Sherlock, self).__init__()
        self.WINDOW_SIZE=WINDOW_SIZE
        self.layers = nn.ModuleList(
            [
                TransformerClassifierBlock(embed_size)
                for _ in range(num_layers)
            ]
        )
        if Multi_Classification:
            out_size = 6
        else:
            out_size = 2
        self.classifier = nn.Linear(embed_size,out_size)
        # self.lstm = nn.LSTM(embed_size, embed_size, num_layers = 1, batch_first=True)
    def forward(self, x):
        # x, _ = self.lstm(x, None)
        out = []
        for layer in self.layers:
            x,_ = layer(x)
            out.append(_)
        # x = torch.mean(x, dim=1)
        all = torch.cat(out, dim=-1)
        x = self.classifier(out[0])
        # x = self.classifier(all)
        return x
    
    

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(True),
            nn.Linear(64, 1)
        )
    def forward(self, encoder_outputs):
        energy = self.projection(encoder_outputs)
        weights = F.softmax(energy.squeeze(-1), dim=1)
        outputs = (encoder_outputs * weights.unsqueeze(-1)).sum(dim=1)
        return outputs, weights 
class SA_LSTM(nn.Module):
    def __init__(self,WINDOW_SIZE,INPUT_SIZE,Hidden_SIZE,LSTM_layer_NUM,Multi_Classification):
        super(SA_LSTM, self).__init__()
        self.WINDOW_SIZE = WINDOW_SIZE
        self.Hidden_SIZE = Hidden_SIZE
        self.LSTM_layer_NUM = LSTM_layer_NUM
        self.BN = nn.BatchNorm1d(self.WINDOW_SIZE)
        self.lstm = nn.LSTM(input_size=INPUT_SIZE,
                            hidden_size=Hidden_SIZE,
                            num_layers=LSTM_layer_NUM,
                            batch_first=True
                            )
        self.attention = SelfAttention(Hidden_SIZE)
        if Multi_Classification:
            self.out = nn.Linear(Hidden_SIZE, 6)
        else:
            self.out = nn.Linear(Hidden_SIZE, 2)

    def forward(self, x):
        x=self.BN(x)
        r_out, hidden = self.lstm(x, None)
        r_out, attn_weights = self.attention(r_out)
        out = self.out(r_out)
        return out
    

class LSTM(nn.Module):
    def __init__(self,WINDOW_SIZE,INPUT_SIZE,Hidden_SIZE,LSTM_layer_NUM,Multi_Classification ):
        super(LSTM, self).__init__()
        self.WINDOW_SIZE=WINDOW_SIZE
        self.INPUT_SIZE=INPUT_SIZE
        self.Hidden_SIZE=Hidden_SIZE
        self.LSTM_layer_NUM=LSTM_layer_NUM
        self.BN = nn.BatchNorm1d(self.WINDOW_SIZE)
        self.lstm = nn.LSTM(input_size=self.INPUT_SIZE,
                             hidden_size=self.Hidden_SIZE,
                             num_layers=self.LSTM_layer_NUM,
                             batch_first=True,
                             )
        if Multi_Classification:
            self.out = nn.Linear(self.Hidden_SIZE, 6)
        else :
            self.out = nn.Linear(self.Hidden_SIZE, 2)

    def forward(self, x):
        x = self.BN(x)
        r_out, (h_n1, h_c1) = self.lstm(x, None)
        out = self.out(r_out[:, -1, :])
        return out