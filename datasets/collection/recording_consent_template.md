# Recording consent (draft)

Version: `md003a2-draft-1`

This page is a draft for later review. It is not legal advice, not a privacy policy, and not evidence that any law or policy has been met. Do not use it with a participant until an appropriate reviewer has approved the wording, the retention period, and the deletion procedure.

No person has consented. No signature line below has been used.

## What is being asked

The collector asks permission to record the participant's voice for research on a speech codec in the MicroDuplex-200 project. The languages in this pilot are Hindi, English, and Hinglish.

The recording is a 24 kHz WAV file, plus a transcript, a language label, a script label, a prompt id, and a pseudonymous speaker hash. The manifest must not contain the participant's name, contact details, address, date of birth, government identifier, health information, or payment details.

## Proposed permitted use

If a reviewer later approves this form, the only use written into the manifest is `md003_codec_research`: studying whether a small causal codec can reconstruct speech in the three languages.

That proposed use does not include selling the recording, publishing the raw audio, identifying the speaker, or training a model before the collector has an approved consent record. A wider use needs a new consent decision. This draft does not grant those rights.

## What the participant decides

The participant may refuse. Refusal does not need a reason. Recording starts only after the participant has agreed to the reviewed form and the collector has assigned a consent record id.

The participant may stop a take and ask for that take to be deleted immediately.

## Withdrawal

The participant may withdraw later by telling the collector. Withdrawal does not need a reason. The collector then:

1. Sets `withdrawal_status` to `withdrawn` and does not leave `consent_status` as `approved`.
2. Deletes the WAV file.
3. Removes the manifest row.
4. Deletes the private link between the consent record id, the pseudonym, and the person. That link is never stored in this repository.
5. Runs the speech validator and the acquisition validator again and checks that the recording id, content hash, and speaker hash are gone.

A withdrawn recording is not usable. Keeping the file after withdrawal is a handling failure.

## Retention

This draft sets no retention period. The reviewer must choose how long an approved recording may be kept, where it is stored, and who can open it. Until that choice is written down and accepted, do not collect audio.

## Acknowledgement

Participant reference used only on the paper form, not in the git manifest: ________

Consent record id: ________

Date: ________

Participant agreement: ________

Collector name: ________

Reviewer acceptance, still blank for this draft: ________
