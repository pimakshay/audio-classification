# Choosing the right models

## constraints
1. <2DB RAM
2. Can use pre-trained models (but must be self-contained)
3. Only ~100 labelled audio clips for training

## considerations
1. Transfer learning from a pretrained model
2. Direct audio classificatio vs (transcription+text classification) ["Harmful" depends more on what is said (linguistic meaning) than on how it's said]
3. Model must be small enough to fit laptops or even mobile devices


## Findings
1. Inference on one audo file transcription on lenovo thinkpad E15
2. Training time for classical models
3. Training time for pre-trained models
4. Sentence embeddings (openai) + classical logistic regression
