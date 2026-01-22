import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MidiAudioDataset
import time
import os
from tqdm import tqdm

# TRAINING PARAMETERS CONFIGURATION
SR = 22050 
N_MELS = 128
HOP_LENGTH = 256
HIDDEN_DIM = 256
N_HEADS = 8
N_LAYERS = 6
BATCH_SIZE = 16
START_EPOCH = 208 # in case we stop and resume training, must change start epoch to where we left
NUM_ADDITIONAL_EPOCHS = 492
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONTEXT_WINDOW_SEC = 1 # context window in seconds

"""
the model is of transformer. each new frame is a result of the previous 86 frames (which  corresponds to 1 seconds)
you might wanna increase the window length for slower & reverby recordings, but remember the complexity goes up crazy O(n^2)
"""

class MidiAudioTransformer(nn.Module):
    def __init__(self, n_mels, hidden_dim, n_heads, n_layers):
        super().__init__()
        self.midi_embed = nn.Linear(131, hidden_dim)
        self.mel_embed = nn.Linear(n_mels, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_head = nn.Linear(hidden_dim, n_mels)
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
            if isinstance(module, nn.Linear):
                # Best for Transformer linear layers
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                # Keep LayerNorm neutral at the start
                torch.nn.init.constant_(module.bias, 0)
                torch.nn.init.constant_(module.weight, 1.0)

    def forward(self, midi, mel):
        x = self.midi_embed(midi) + self.mel_embed(mel)
        seq_len = x.size(1)
        mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1).to(DEVICE)
        x = self.transformer(x, mask=mask)
        return self.output_head(x)


def train():
    dataset = MidiAudioDataset("audio/training_violin.wav", "midi/training_violin.mid", SR, N_MELS, HOP_LENGTH)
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

    total_epochs = START_EPOCH + NUM_ADDITIONAL_EPOCHS
    print(f"Resuming training on {DEVICE}. Target: Epoch {total_epochs}")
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