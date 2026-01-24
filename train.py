import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import os
from tqdm import tqdm
from dataset import MidiAudioDataset
import math
import torch.nn.functional as F

from config import SR,  N_MELS, HOP_LENGTH, HIDDEN_DIM, N_HEADS, N_LAYERS, BATCH_SIZE, START_EPOCH, TARGET_EPOCHS, LR, CONTEXT_WINDOW_SEC

"""
the model is of transformer. each new frame is a result of the previous 86 frames (which  corresponds to 1 seconds)
you might wanna increase the window length for slower & reverby recordings, but remember the complexity goes up crazy O(n^2)
"""
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class RelativeMultiheadAttention(nn.Module):
    def __init__(self, d_model, nhead, max_len=128):
        super().__init__()
        self.nhead = nhead
        self.d_k = d_model // nhead
        self.max_len = max_len
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
        # Relative Positional Embeddings: Shared across heads
        # Covers distance from -(max_len-1) to +(max_len-1)
        self.rel_embed = nn.Parameter(torch.randn(2 * max_len - 1, self.d_k))

    def forward(self, x, mask=None):
        batch_size, seq_len, d_model = x.size()
        
        q = self.q_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)

        # 1. Content-to-Content Scores
        content_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 2. Relative Position Scores (Content-to-Position)
        # Create relative indices matrix: [seq_len, seq_len]
        range_vec = torch.arange(seq_len, device=x.device)
        rel_indices = range_vec[None, :] - range_vec[:, None] + (self.max_len - 1)
        rel_indices = torch.clamp(rel_indices, 0, 2 * self.max_len - 2)
        
        # [seq_len, seq_len, d_k]
        rel_pos_embeds = self.rel_embed[rel_indices]
        
        # Efficiently compute q * rel_pos_embeds.transpose
        # Result: [batch, nhead, seq_len, seq_len]
        rel_scores = torch.einsum('bhqd,qkd->bhqk', q, rel_pos_embeds) / math.sqrt(self.d_k)
        
        scores = content_scores + rel_scores

        if mask is not None:
            scores = scores.masked_fill(mask == float('-inf'), float('-inf'))

        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        
        return self.out_linear(context)

class RelativeTransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.attn = RelativeMultiheadAttention(d_model, nhead)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x, mask=None):
        # Norm First architecture
        x2 = self.norm1(x)
        x = x + self.dropout(self.attn(x2, mask=mask))
        x = x + self.mlp(self.norm2(x))
        return x

class MidiAudioTransformer(nn.Module):
    def __init__(self, n_mels, hidden_dim, n_heads, n_layers):
        super().__init__()
        self.midi_embed = nn.Linear(131, hidden_dim)
        self.mel_embed = nn.Linear(n_mels, hidden_dim)
        
        # Replace standard encoder with relative blocks
        self.layers = nn.ModuleList([
            RelativeTransformerBlock(hidden_dim, n_heads) for _ in range(n_layers)
        ])
        
        self.output_head = nn.Linear(hidden_dim, n_mels)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.constant_(module.bias, 0)
            torch.nn.init.constant_(module.weight, 1.0)

    def forward(self, midi, mel):
        x = self.midi_embed(midi) + self.mel_embed(mel)
        
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device) * float('-inf'), diagonal=1)
        
        for layer in self.layers:
            x = layer(x, mask=mask)
            
        return self.output_head(x)


def train():
    dataset = MidiAudioDataset("audio/training_vsl.wav", "midi/training_vsl.mid", SR, N_MELS, HOP_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MidiAudioTransformer(N_MELS, HIDDEN_DIM, N_HEADS, N_LAYERS).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # load existing checkpoint, if there is
    checkpoint_path = "model.pth"
    if os.path.exists(checkpoint_path):
        print(f"Loading existing weights from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    else:
        print("No checkpoint found. Starting from scratch.")
        global START_EPOCH
        START_EPOCH = 1

    # if there are no (more than e-7) improvements for 10 epochs, learning rate is dropped by half 
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=10, 
    threshold=1e-7,
    threshold_mode = 'abs'
    )

    criterion_mse = nn.MSELoss(reduction='none')
    criterion_l1 = nn.L1Loss()
    freq_weights = torch.linspace(2.0, 1.0, N_MELS).to(DEVICE)

    total_epochs = TARGET_EPOCHS
    print(f"Traning training on {DEVICE}. Target: Epoch {total_epochs}")
    start_time = time.time()
    for epoch in range(START_EPOCH, total_epochs + 1):
        
        epoch_loss = 0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}/{total_epochs}")

        model.train()
        for midi, mel_in, mel_target in progress_bar:
            midi, mel_in, mel_target = midi.to(DEVICE), mel_in.to(DEVICE), mel_target.to(DEVICE)
            
            optimizer.zero_grad()
            output = model(midi, mel_in)
            
            # we basically have three cost criteria: mean squared error and mean absolute error and differential.
            # the 'differential' part calculates the differences between time frames, to avoid glitchy sound.
            weighted_mse = (criterion_mse(output, mel_target) * freq_weights).mean()

            diff = output[:, 1:, :] - output[:, :-1, :] 
            temporal_loss = torch.mean(torch.abs(diff))

            loss = weighted_mse + (0.1 * temporal_loss)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            
            current_lr = optimizer.param_groups[0]['lr']
            progress_bar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{current_lr:.1e}")

        avg_loss = epoch_loss / len(dataloader)
        elapsed = time.time() - start_time
        hours = ('000'+str(int(elapsed // (60*60))))[-3:]
        minutes = ('0'+str(int((elapsed % (60*60))//60 )))[-2:]
        seconds = ('0'+str(int(elapsed % 60)))[-2:]
        
        # steping the scheduler based on the average epoch loss
        scheduler.step(avg_loss)
        
        torch.save(model.state_dict(), "model.pth")
        print(f"Epoch {epoch} Complete. Avg Loss: {avg_loss:.7f} | Elapsed Time: "+hours+"h:"+minutes+"m:"+seconds+"s")

if __name__ == "__main__":
    train()
