# MD-015 recording governance

This applies only if a later written approval lifts the hold and authorizes a recording round. This document does not start that round.

Eligibility, age bounds, and who may invite someone: [DECISION REQUIRED]. No invitation is authorized now.

Roles: one participant on the user channel and one participant on the companion channel, each with their own consent reference. A staff member may operate the recorder only under the access rule below. Staff are not given the participant's name inside the training manifest.

Capture: two files, one clock, original media kept, a 24 kHz 16-bit PCM copy only as a derivative for the frozen EnCodec encoder. Environment (room, device model): recorded in the manifest, chosen by the protocol the reviewer accepts.

Consent verification: the stored consent version must be an approved id, not `md003a2-draft-1` and not `md015-consent-draft-0`, and `consent_review.json` must show `approved: true` with an evidence reference. Until that is true, the quality checker rejects the row.

Identifiers: pseudonyms only. The link from pseudonym to person stays outside this repository. [DECISION REQUIRED: where that link is stored and who can open it.]

Transfer and access: [DECISION REQUIRED: encrypted path, named roles, and a log]. Annotation staff see audio and pseudonyms, not legal names. Every copy, delete, and export needs an audit entry with actor, timestamp, and recording id.

Retention and deletion follow the withdrawal policy once the organization picks it. Annotation access ends when the row is removed.
