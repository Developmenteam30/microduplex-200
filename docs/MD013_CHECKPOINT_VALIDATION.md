# MD-013 checkpoint validation

Format `md013-candidate-c-1` can name five states: `candidate_c_random_baseline`, `candidate_c_training_ready`, `candidate_c_training_in_progress`, `candidate_c_trained`, and `candidate_c_best_validation`.

The writer accepts `candidate_c_random_baseline` only when training is unauthorized and the optimizer step count is 0. It accepts `candidate_c_training_ready` only when an external record sets training authorized, data gates clear, and steps still 0. It accepts the three training states only when that record sets training authorized, a run id, and a step count above 0. Those records do not exist. The checks refused a trained claim, an in-progress claim with no run id, and a training-ready claim while the gates are blocked.

The file that was written is a random baseline in a temporary directory. It stores the architecture id, the configuration hash, the weights, a null optimizer, a null scheduler, the initialization seed and the CPU RNG state, epoch 0, step 0, empty dataset and split hashes, the EnCodec and adapter hashes, a null teacher, the readiness loss weights, empty validation metrics, and the environment. The file was 15,959,850 bytes. It was deleted. Nothing labelled trained was written.

A second Candidate C module loaded that file. The digests matched. The module that was saved kept its original weights. Load refuses a payload whose `trained` flag is true.
