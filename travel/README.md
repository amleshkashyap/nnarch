C:\Users\amlesh\PycharmProjects\nnarch\travel\FineTuneFunctionary.py:6: FutureWarning: Support for Python 3.9 will be dropped in the next release (after its end-of-life on October 31, 2025). Please upgrade to Python 3.10 or newer.
  from trl import DPOTrainer, DPOConfig

Loading checkpoint shards: 100%|██████████| 4/4 [00:09<00:00,  2.44s/it]

Extracting prompt in train dataset: 100%|██████████| 5/5 [00:00<00:00, 1615.56 examples/s]

Applying chat template to train dataset: 100%|██████████| 5/5 [00:00<00:00, 1660.19 examples/s]

Tokenizing train dataset:   0%|          | 0/5 [00:00<?, ? examples/s]Token indices sequence length is longer than the specified maximum sequence length for this model (9912 > 8192). Running this sequence through the model will result in indexing errors

Tokenizing train dataset: 100%|██████████| 5/5 [00:00<00:00, 121.44 examples/s]

The tokenizer has new PAD/BOS/EOS tokens that differ from the model config and generation config. The model config and generation config were aligned accordingly, being updated with the tokenizer's values. Updated tokens: {'eos_token_id': 128001, 'pad_token_id': 128001}.

  0%|          | 0/3 [00:00<?, ?it/s]
  C:\Users\amlesh\anaconda3\envs\ml_gpu\lib\site-packages\torch\utils\checkpoint.py:87: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(

 33%|███▎      | 1/3 [18:39<37:18, 1119.42s/it]
 C:\Users\amlesh\anaconda3\envs\ml_gpu\lib\site-packages\torch\utils\checkpoint.py:87: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(

 67%|██████▋   | 2/3 [38:50<19:33, 1173.11s/it]
 C:\Users\amlesh\anaconda3\envs\ml_gpu\lib\site-packages\torch\utils\checkpoint.py:87: UserWarning: None of the inputs have requires_grad=True. Gradients will be None
  warnings.warn(

 100%|██████████| 3/3 [59:04<00:00, 1181.56s/it]

{'train_runtime': 3544.6906, 'train_samples_per_second': 0.004, 'train_steps_per_second': 0.001, 'train_loss': 0.23214139540990195, 'epoch': 3.0}

Fine-tuning completed successfully!

