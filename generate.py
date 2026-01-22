import torch
import numpy as np
import librosa
import pretty_midi
import soundfile as sf
import scipy.ndimage
from train import MidiAudioTransformer, SR, N_MELS, HOP_LENGTH, HIDDEN_DIM, N_HEADS, N_LAYERS, DEVICE, CONTEXT_WINDOW_SEC
from tqdm import tqdm

def enhance_spectrogram(mel_spec, upscale_factor=4, sigma_v=1.0):

    # increases resolution and adds a bit blur to reduce glitchyness

    enhanced = scipy.ndimage.zoom(mel_spec, (upscale_factor, 1), order=3)
    
    enhanced = scipy.ndimage.gaussian_filter(enhanced, sigma=(sigma_v, sigma_v)) 
    
    return enhanced

def generate_audio(midi_path, model_path, output_path, upscale=1):

    model = MidiAudioTransformer(N_MELS, HIDDEN_DIM, N_HEADS, N_LAYERS).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    pm = pretty_midi.PrettyMIDI(midi_path)
    duration = pm.get_end_time()
    num_frames = int(librosa.time_to_frames(duration, sr=SR, hop_length=HOP_LENGTH))
    
    midi_data = torch.zeros((1, num_frames, 131)).to(DEVICE)
    
    for instr in pm.instruments:
        for note in instr.notes:
            start_f = int(librosa.time_to_frames(note.start, sr=SR, hop_length=HOP_LENGTH))
            end_f = int(librosa.time_to_frames(note.end, sr=SR, hop_length=HOP_LENGTH))
            if start_f < num_frames:
                midi_data[0, start_f:min(end_f, num_frames), note.pitch] = note.velocity / 127.0
        
        for pb in instr.pitch_bends:
            f = int(librosa.time_to_frames(pb.time, sr=SR, hop_length=HOP_LENGTH))
            if f < num_frames:
                midi_data[0, f:, 128] = (pb.pitch + 8192) / 16384.0
                
        for cc in instr.control_changes:
            f = int(librosa.time_to_frames(cc.time, sr=SR, hop_length=HOP_LENGTH))
            if f < num_frames:
                if cc.number == 11:
                    midi_data[0, f:, 129] = cc.value / 127.0
                elif cc.number == 64:
                    midi_data[0, f:, 130] = cc.value / 127.0


    # our seed here. you might start with noise as well rather than pure zeros. i couldn't quite decide which one works best. 
    generated_mel = torch.zeros((1, num_frames, N_MELS)).to(DEVICE)
    
    with torch.no_grad():
        WINDOW = int(CONTEXT_WINDOW_SEC*SR/HOP_LENGTH)
        for t in tqdm(range(num_frames - 1), desc="Generating"):
            start_idx = max(0, t - WINDOW -1)
            # the context windows for the prediction of next frame
            midi_slice = midi_data[:, start_idx:t+1, :]
            mel_slice = generated_mel[:, start_idx:t+1, :]
            
            prediction = model(midi_slice, mel_slice) # as said in training, next frame is based on previous 85 frames of audio and midi input.
            pred_frame = prediction[0, -1, :]
            
            pred_frame = torch.clamp(pred_frame, min=0.0, max=12.0)
            pred_frame = torch.nan_to_num(pred_frame, nan=0.0)
            generated_mel[0, t+1, :] = pred_frame

    # we are tone generating spectrogram. now final touch and save.
    # but i recommend that u don't upscale the spectrgram until you're sure, as it takes time compared to the generation of the original spectrogram.
    print("Refining Frequency Resolution...")
    mel_np = torch.expm1(generated_mel[0]).cpu().numpy().T
    
    if upscale != 1:
        mel_enhanced = enhance_spectrogram(mel_np, upscale_factor=upscale, sigma_v=0.8)
        print("Reconstructing with High-Res Frequency...")
    else:
        mel_enhanced = mel_np
        print("Reconstructing...")
    
    # we are using Giffin-Lim algorithm to reproduce waevform from spectrogram.
    S = librosa.feature.inverse.mel_to_stft(
        mel_enhanced,
        sr=SR,
        n_fft=1024,
        fmin=0.0,
        fmax=SR/2.0
    )
    
    y_out = librosa.griffinlim(S, hop_length=HOP_LENGTH, n_iter=150, momentum=0.99)
    
    y_out = librosa.util.normalize(y_out)
    sf.write(output_path, y_out, SR)
    print(f"Saved audio to {output_path} (Duration: {len(y_out)/SR:.2f}s)")

if __name__ == "__main__":
    generate_audio("midi/validation_violin.mid", "model.pth", "audio/validation_violin.wav", upscale=1)