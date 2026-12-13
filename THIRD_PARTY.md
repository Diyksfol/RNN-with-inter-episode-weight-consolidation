# Third-party code and data

Parts of the E0 package originate in [BlinkDL/RWKV-LM](https://github.com/BlinkDL/RWKV-LM/tree/2eebb381a6160837ac45896c60d6963ef3cda929). See the [upstream Apache 2.0 license](third_party/RWKV-LM-LICENSE.txt).

- `model.py` adapts RWKV-v7 demo, recurrent inference and torch fallback code to batched execution, LoRA and checkpoint-derived dimensions.
- `wkv7_src.py` embeds the upstream FP32 CUDA sources in Python strings. The reproduction scripts select the PyTorch implementation.
- `tokenizer.py` adapts the World tokenizer, handles missing byte sequences, and uses literal-only vocabulary parsing.

The upstream license applies to the respective upstream material. No checkpoint, downloaded vocabulary, Wikipedia text, generated training corpus, private correspondence or notebook output is distributed here.

External inputs, fetched separately for local research, are [BlinkDL/rwkv7-g1](https://huggingface.co/BlinkDL/rwkv7-g1/tree/297897094a297914731a624d3baa489cb319a4f7), [World vocabulary](https://github.com/BlinkDL/RWKV-LM/blob/2eebb381a6160837ac45896c60d6963ef3cda929/RWKV-v7/rwkv_vocab_v20230424.txt) and [Wikimedia Wikipedia, Russian 20231101](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.ru). Wikipedia articles are by the respective Wikipedia contributors. See the dataset card and original article histories for attribution and terms.
