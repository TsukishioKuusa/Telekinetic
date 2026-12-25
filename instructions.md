I'm adding a new decoder branch to an existing research project, and I need you to implement it. Start by reading the repo so you understand what's already there, then tell me your plan before writing code.

## Project background

This project controls a myCobot robot arm from a Muse 2 EEG headband using a "two-key" safety gate:

- Key 1 (neural proposal): a decoder detects sustained eyes-closed alpha (8-12 Hz) to select a named pose. Currently this is EEGNetv4 from braindecode, trained per participant on 1.0 s windows with a 125 ms hop, bandpassed 1-40 Hz.
- Key 2 (confirmation): a deliberate jaw clench, detected by a deterministic DSP rule (20-100 Hz bandpass, 50 Hz notch, RMS envelope, calibrated threshold) on TP9/TP10.
- Motion veto: an IMU threshold suppresses both keys during head movement.
- Verifier: a deterministic checker on the robot's Raspberry Pi enforces joint, speed and workspace limits.

Muse 2 gives 4 EEG channels (TP9, AF7, AF8, TP10) at 256 Hz and IMU at 52 Hz. Sessions are recorded through Lab Streaming Layer into XDF files. Offline ablations already compare EEGNetv4 against ShallowFBCSPNet and Welch 8-12 Hz power + LDA.

## What I want

Add Meta's Universal Brain Model (UBM) as one more Key 1 decoder in the OFFLINE ablation, so I can compare it against the existing decoders on recorded sessions. UBM is a pretrained encoder: it turns EEG windows into embeddings, and a small per-participant classifier on top makes the select / no-select decision. The encoder stays frozen.

The research question is whether UBM produces fewer or more false proposals than EEGNet, especially during idle segments with talking, chewing, yawning and head movement. So the comparison must report false proposals per idle minute, not just accuracy.

## What must not change

Key 2, the motion veto, the verifier and the online control loop are out of scope. The paper's safety argument depends on Key 2 being independent of the neural decoder, so UBM must never feed the clench detector. Don't connect UBM to anything that can move the arm. If you think a change outside the Key 1 offline path is needed, stop and ask me.

## What I know about UBM (verify against the installed package)

- Install: pip install universal-brain. Requires Python 3.12+. Weights download from Hugging Face on first use. Repo: github.com/facebookresearch/universal-brain
- API: from universal_brain import load_encoder, load_processor. load_encoder("tiny", device="eeg") and load_processor("tiny", device="eeg"). Here "device" means recording device type, not cuda/cpu.
- Checkpoints: xtiny, tiny, small, base. Use tiny by default and make the size a config option.
- Expected EEG input: 200 Hz, bandpass 0.1-75 Hz, notch at 50 and 60 Hz, robust per-channel scaling clipped at +-20, 8 s windows. One token = 0.5 s of one channel.
- The encoder takes x with shape (windows, channels, samples) plus channel_positions: 3D electrode positions in MNI305, in metres.
- Output: tokens with shape (windows, channels * patches, width). For Muse 2 that is 4 channels * 16 patches = 64 tokens per 8 s window. Mean over dim 1 gives one vector per window.
- The processor can read an MNE-readable file and produce the encoder inputs, including channel positions.

I took these from the README and have not run the code myself. Read the package source to confirm each point, and tell me where reality differs.

## Things I don't know and need you to find out

1. Channel positions for TP9, AF7, AF8, TP10 in the frame UBM expects. My suggested route: build an MNE Raw from a recording with a standard montage, pass it through the processor, and reuse the resulting channel_positions tensor. Check that the values are plausible (metres, left/right symmetric) rather than trusting them blindly.
2. Whether the encoder accepts windows shorter than 8 s, and whether the token order is channel-major or time-major. I want to be able to pool only the tokens from the last 1-2 s of a window, to reduce decision latency, so I need the token layout to be certain. Verify it with a small test rather than assuming.
3. Whether the existing environment is on Python 3.12+. If not, tell me the options before changing anything.

## Implementation outline

1. Preprocessing fork: from the same raw XDF data, add a UBM path (resample 256 -> 200 Hz, 0.1-75 Hz bandpass, 50/60 Hz notch, robust scaling, clip) alongside the existing 1-40 Hz path. Don't alter the existing path. Reuse the package's own preprocessing if it can be applied to in-memory arrays, so we match pretraining exactly.
2. Embedding extraction: slide an 8 s window over each session with a configurable hop (default 0.5 s), run the frozen encoder under torch.no_grad(), and cache embeddings to disk per participant and session, since they don't change between experiments. Support two pooling modes: mean over all tokens, and mean over tokens from the last N patches (N configurable).
3. Classifier head: LDA and logistic regression from scikit-learn on the embeddings, trained per participant.
4. Evaluation: plug into the existing ablation code so UBM appears next to the current decoders with the same metrics and the same splits. Splits must be by block or session, never by overlapping windows. With 8 s windows and a 0.5 s hop the overlap is heavy, so make sure no window in the test set shares samples with a training window.
5. Report, per participant: balanced accuracy, false proposals per idle minute (broken down by idle activity if the markers allow), and detection latency relative to the cue. Also log encoder inference time per window on CPU.

## How to work

- First read the repo: README, the existing decoder and ablation code, the data loading and XDF handling, configs, and any tests. Then summarise back to me what exists, how labels and markers are represented, and where the UBM branch would attach. Also tell me which robot model the code targets (the paper draft says myCobot 280 Pi but the arm I have is a 320); just report it, don't change it.
- Follow the repo's existing structure, naming and config conventions rather than introducing new ones.
- If no recorded data is available in the repo, build the pipeline against a small synthetic XDF-shaped fixture and say clearly that results are not real.
- Add tests for the parts that could fail silently: output shapes, the token layout assumption, the no-overlap split, and that the UBM preprocessing leaves the existing preprocessing output unchanged.
- When you finish, give me a short summary: what you built, what you verified by running it, what you could not verify, and any place where the UBM facts above turned out to be wrong.