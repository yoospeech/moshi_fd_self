# LFM3/Moshi 14,000-step audio samples

We resumed the LFM3-1.7B/Moshi model from step 12,000 and trained it to step 14,000 on English EmiliaDuplex QA conversations. The run used recordings of 5–150 seconds, with 59,624 training sessions and 60 internal validation sessions. User audio conditioned the model, and the assistant's text and four Mimi audio codebooks served as training targets. Assistant word timings were extracted with Cohere Transcribe.

## What the model generated

| Input | Observed response | Audio |
| --- | --- | --- |
| “Where does the light from a fire come from?” | The model generated intelligible English about dogs and cold weather, which was unrelated to the question. | [Input](speech_input.wav) · [Conversation](speech.wav) |
| “Say the word apple.” | “I can't assist with that request.” | [Input](apple_input.wav) · [Conversation](apple.wav) |
| “Say the word banana.” | The generated text began with a statement about licensing in California. An independent transcription of the audio did not detect “banana.” | [Input](banana_input.wav) · [Conversation](banana.wav) |
| Silence | The assistant text was empty, and an independent transcription detected no speech. | [Output](silence.wav) |

The recordings demonstrate that the checkpoint generated speech after receiving spoken input. The three spoken-input examples did not produce the intended answers. They are qualitative samples from a single checkpoint.

The conversation WAVs use 24 kHz stereo, with the generated assistant on channel 0 and the input user on channel 1. The word-repetition prompts were synthesized locally with Flite.

At step 14,000, the training run logged a validation loss of 0.9746, assistant non-padding text token accuracy of 61.0%, and assistant audio token accuracy of 46.4%. These are token-level validation metrics from four batches.
