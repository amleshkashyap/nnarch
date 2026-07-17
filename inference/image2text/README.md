Using a slow image processor as `use_fast` is unset and a slow processor was saved with this model. `use_fast=True` will be the default behavior in v4.52, even if the model was saved with a slow processor. This will result in minor differences in outputs. You'll still be able to use a slow processor with `use_fast=False`.

Loading checkpoint shards: 100%|██████████| 4/4 [00:18<00:00,  4.64s/it]

Setting `pad_token_id` to `eos_token_id`:128001 for open-end generation.

Runtime: 242.896619 seconds