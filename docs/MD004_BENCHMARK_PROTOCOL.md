# MD-004 benchmark protocol

The script is `scripts/benchmark_md004.py`. It reads the accepted FLEURS validation rows from the existing manifests. The training split is not scored. The test split is not opened. Protected checkpoint and manifest hashes are checked before and after the run.

## Audio

Each file is 24 kHz, mono, 16-bit PCM, scaled by dividing by 32,768. No resampler runs. A clip shorter than 24,000 samples is skipped. A longer clip is cut to its first 48,000 samples, which is 2.0 seconds. This run scored 204 Hindi clips and 108 English clips. Every scored pair matched in length after the codec output was trimmed to the reference.

STOI and ESTOI use pystoi 0.4.1 through `stoi_pair`. A score is kept only when pystoi emits no short-frame warning. SNR is unscaled and at zero lag. Correlation is mean-centered. Spectral convergence uses the stable implementation, with silent frames removed. RMS ratio is reconstruction RMS divided by reference RMS. Peak amplitude is the maximum absolute reconstruction sample. Real-time factor is wall time divided by the reference duration, on this desktop CPU.

## Operating points

EnCodec uses the official 0.1.1 loader and `set_target_bandwidth` at 6.0 and 24.0. SNAC uses `SNAC.from_pretrained("hubertsiuzdak/snac_24khz")`. Its noise block is seeded with 20261202 before each decode. Mimi uses `MimiModel.from_pretrained("kyutai/mimi")` from transformers 4.46.3, with `num_quantizers=8`. DAC is recorded as not run, with the install error kept verbatim.

## Streaming test

For each runnable model, one validation clip is reconstructed offline and again as independent hops. The hop is 320 samples for EnCodec, 512 for SNAC, and 1,920 for Mimi. No hidden state is passed, because the called methods do not accept a convolution cache. The maximum absolute difference is the continuity result. A chunk API that forgets its state is not counted as streaming.

## Listening

For each runnable operating point, the first sorted validation clip and the middle clip of each language are written as source and reconstruction WAV files. The manifest is `reports/md004_listening_manifest.csv`. A listener should play the source, then the reconstruction, and write an intelligibility score in `listener_score`. The column is empty. No score is inferred from STOI or SNR.

## Package files

Official checkpoint bytes are the files that were loaded, or the GitHub release size for DAC. The int8 files under `reports/md004/int8/` are per-tensor integer copies of the loaded floats. They were not decoded, so their size is not a quality result. Torch, torchaudio, and transformers are runtime libraries and are not added to the 200 MB neural total.
