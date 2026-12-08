# MD-003A6 licence audit

This is a record of the licence text found on the cited pages. It is not a clearance to download, train, or ship a model. Where an upstream right was not found, the candidate stays unaccepted. An aggregate licence is not treated as a replacement for that upstream right.

No dataset is cleared for download. `reports/md003a6_dataset_candidates.json` has `cleared_for_download: 0`.

## Common Voice 27.0 Hindi and English

The Mozilla Data Collective pages for [Hindi](https://mozilladatacollective.com/datasets/cmu5vlext009to107ev1s9lk8) and [English](https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo) name Creative Commons Zero v1.0 Universal and link to the SPDX CC0-1.0 entry. The same pages say it is forbidden to identify speakers and forbidden to re-host or re-share the dataset.

Those two sentences are extra terms on the download page. This audit does not decide whether they survive a CC0 waiver. Until that is reviewed, the files are not accepted, and they must not be committed to this repository.

The pages describe read speech. They do not describe a second speaker, overlap, or interruption labels.

## IndicVoices

The [dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices) says the release is CC-BY-4.0. The card is one collection, not a wrapper over unrelated published corpora, so there is no second licence tag to override. The collection itself mixes read, extempore, and telephone conversation. The [paper](https://arxiv.org/html/2403.01926) describes those channels. It does not attach a separate licence to the 8 kHz calls.

CC-BY-4.0 would require attribution if a later use is approved. That is not the blocker. The blocker for this pilot is the missing current Hindi duration, the 8 kHz conversation channel, and the absence of overlap labels.

## Kathbath

Two statements were found:

- The [HF dataset tag](https://huggingface.co/datasets/ai4bharat/Kathbath) says `cc-by-4.0`.
- The [card text](https://huggingface.co/datasets/ai4bharat/Kathbath) and the [IndicSUPERB README](https://github.com/AI4Bharat/indicSUPERB/blob/master/README.md) say the raw text is from IndicCorp, AI4Bharat does not own it, and the packaging is placed under CC0.

The CC0 sentence applies to the packaging the authors say they created. It does not state a licence for the website text. The HF tag does not remove that gap. Kathbath is not accepted.

## OpenSLR 103

[info.txt](https://openslr.org/resources/103/info.txt) points to Open Use of Data Agreement 1.0, licence id `f1f352a6-243f-4905-8e00-389edbca9e83`. The text read at that id allows use and redistribution of results, and section 4.1 says the provider does not warrant that it has any rights in the data. The [Hindi summary](https://openslr.org/103/) says the sentences come from Hindi stories. Story copyright was not found in the O-UDA page. The candidate stays unresolved for that reason, and the audio is 8 kHz.

## OpenSLR 118

[info.txt](https://www.openslr.org/resources/118/info.txt) says the data may be used freely for academic purposes and that commercial use needs permission from contact@gramvaani.org. No separate upstream corpus was named beyond GramVaani. The stated academic permission is not a decision that this research download is authorized. The file was not fetched.

## Shrutilipi

The [HF card](https://huggingface.co/datasets/ai4bharat/Shrutilipi) says CC-BY-4.0. The [paper](https://arxiv.org/abs/2208.12666) says the audio and transcripts come from All India Radio archives. No Prasar Bharati or AIR grant was found. The miners' CC-BY tag does not show that the broadcaster licensed the bulletins. The HF Hindi example count also does not match the paper's Hindi sentence count, so the card and the paper are not one verified version.

## agarwalayushi/hinglish

The [card](https://huggingface.co/datasets/agarwalayushi/hinglish) releases the compilation under CC-BY-4.0 and tells users that each constituent dataset keeps its own licence. Sources marked “See source” were not opened. Common Voice 17 Hindi is an older input than corpus 27.0. Kathbath is included, with the text-rights gap above. Removing cross-talk does not create a licence. The wrapper is not accepted as permission to use every row.

## What the checker enforces

`microduplex/open_data.py` rejects a missing licence, a “see source” licence, an unreviewed upstream, an unresolved upstream, an aggregate flag that claims to override upstream terms, and any participant consent id. A complete licence record still needs `download_authorized: true` before it is cleared. Every shipped candidate has that flag set to false.

The participant consent files and the C1, C2, and C3 caps were not changed.
