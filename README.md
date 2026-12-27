# Voice and Music Source Separation

A PyTorch U-Net separates spoken voice from background music in a mixed
recording. The model predicts a time-frequency mask, and the voice is
rebuilt from the masked spectrogram. A PatchGAN discriminator variant tests
whether adversarial loss helps separation, especially at low SNR where the
voice is buried under loud music.

## Results

Test SDR in dB, 100 files per SNR, averaged across 2 seeds. Higher is better.

<img src="results.png" alt="SDR evaluation results for all 8 models at SNRs of -10, -5, 0, and 5 dB" width="360">

The hypothesis was that adversarial loss would help most at low SNR. It did
not. The L1-only model beat every GAN variant at every SNR, and a smaller
adversarial weight only slowed the damage. The likely cause is an unbalanced
GAN: the PatchGAN discriminator learns faster than the U-Net generator, so
the generator drifts away from the clean voice instead of toward it.

## How it works

- Training data: LibriSpeech spoken voice mixed with MUSDB18 accompaniment,
  3.5 second clips at 8 kHz, at SNRs of -10, -5, 0, and +5 dB,
  20,000 training mixtures in total.
- The generator is a U-Net that takes a mixture magnitude spectrogram
  (STFT, n_fft=512, Hann window, cropped to 256 x 216) and predicts a mask
  in [0, 1]. Voice magnitude = mask * mixture magnitude, rebuilt with the
  mixture phase. Music is the input minus the voice, so voice + music adds
  back up to the original mixture.
- The GAN variant adds a PatchGAN discriminator, with generator loss
  L1 + adv_weight * adversarial loss.

## Try it on your own audio

Clone the repo, install the dependencies, and run the separation script:

```bash
git clone https://github.com/Hitarth1000/audio-source-separation.git
cd audio-source-separation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python separateAudio.py
```

On Mac or Linux, activate the venv with `source .venv/bin/activate` instead
of `.venv\Scripts\activate`.

The script asks for the path to your mixture file, wav or mp3, any length.
It writes two files next to the script:

- `voice.wav` - the separated voice
- `music.wav` - everything else

Files longer than 3.5 seconds work by sliding a 216-frame tile across the
spectrogram with 50% overlap and averaging the predicted masks.

To compare models, change `MODEL_PATH` at the top of `separateAudio.py` to
another file in `models/`, for example a GAN generator checkpoint, and run
it again on the same input. The default, `models/l1_seed0.pt`, is the best
performing model.

## Files

- `AudioSeparation.ipynb` - full notebook: data preparation, training,
  and evaluation. Run it in Google Colab.
- `modelClasses.py` - U-Net generator and PatchGAN discriminator classes
- `separateAudio.py` - separate your own mixture file into voice and music
- `models/` - all trained model checkpoints, L1 and GAN variants
- `results.png` - SDR evaluation for all 8 models
- `requirements.txt` - Python dependencies

## Limits

- Output is 8 kHz mono, so it sounds muffled compared to the original.
- The model trained on spoken voice over music, so singing separates poorly.
- The mixture phase is reused for reconstruction, which caps quality even
  with a perfect mask.