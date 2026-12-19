可以，pytest 支持按「节点 ID」只跑一个测试。

最常用的写法：

uv run pytest tests/test_data.py::test_get_batch

文件::函数名 就是节点 ID。如果是类里的方法，再加一层：tests/test_model.py::TestLinear::test_forward。

几个能省事的参数：

- -x：遇到第一个失败就停，不用看后面几十个连带失败
- -k "linear or embedding"：按名字里的关键词筛，不用记完整路径
- --lf：只重跑上次失败的用例
- --ff：上次失败的先跑，再跑其余的
- -v：显示每个用例全名
- -s：不捕获 stdout，方便看 print 输出
- --collect-only -q：先列出所有节点 ID，挑中再跑

比如 uv run pytest tests/test_model.py -k linear -x -s，只做模型里跟 linear 相关的用例，比较快。

另外，如果在 PyCharm / VS Code 里点单个测试旁边的运行按钮，它本质上也是在跑同样的节点 ID，只是工作目录要确认在仓库根（assignment1-basics），否则相对路径找不到测试。

如果觉得 uv run 启动慢，也可以直接调项目虚拟环境里的 pytest：.venv/bin/python -m pytest tests/test_data.py::test_get_batch，结果一样。不过涉及依赖变化时还是用 uv run 更稳。

tests/test_data.py::test_get_batch PASSED
tests/test_model.py::test_linear PASSED
tests/test_model.py::test_embedding PASSED
tests/test_model.py::test_swiglu PASSED
tests/test_model.py::test_scaled_dot_product_attention PASSED
tests/test_model.py::test_4d_scaled_dot_product_attention PASSED
tests/test_model.py::test_multihead_self_attention PASSED
tests/test_model.py::test_multihead_self_attention_with_rope PASSED
tests/test_model.py::test_transformer_lm  PASSED
tests/test_model.py::test_transformer_lm_truncated_input PASSED
tests/test_model.py::test_transformer_block  PASSED
tests/test_model.py::test_rmsnorm PASSED
tests/test_model.py::test_rope PASSED
tests/test_model.py::test_silu_matches_pytorch PASSED
tests/test_nn_utils.py::test_softmax_matches_pytorch PASSED
tests/test_nn_utils.py::test_cross_entropy PASSED
tests/test_nn_utils.py::test_gradient_clipping PASSED
tests/test_optimizer.py::test_adamw PASSED
tests/test_optimizer.py::test_get_lr_cosine_schedule PASSED
tests/test_serialization.py::test_checkpointing PASSED

-----------------------------------------------------------------------------------

tests/test_tokenizer.py::test_roundtrip_empty  PASSED
tests/test_tokenizer.py::test_empty_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_roundtrip_single_character  PASSED
tests/test_tokenizer.py::test_single_character_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_roundtrip_single_unicode_character  PASSED
tests/test_tokenizer.py::test_single_unicode_character_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_roundtrip_ascii_string  PASSED
tests/test_tokenizer.py::test_ascii_string_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_roundtrip_unicode_string  PASSED
tests/test_tokenizer.py::test_unicode_string_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_roundtrip_unicode_string_with_special_tokens  PASSED
tests/test_tokenizer.py::test_unicode_string_with_special_tokens_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_overlapping_special_tokens  PASSED
tests/test_tokenizer.py::test_address_roundtrip  PASSED
tests/test_tokenizer.py::test_address_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_german_roundtrip  PASSED
tests/test_tokenizer.py::test_german_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_tinystories_sample_roundtrip  PASSED
tests/test_tokenizer.py::test_tinystories_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_encode_special_token_trailing_newlines  PASSED
tests/test_tokenizer.py::test_encode_special_token_double_newline_non_whitespace  PASSED
tests/test_tokenizer.py::test_encode_iterable_tinystories_sample_roundtrip  PASSED
tests/test_tokenizer.py::test_encode_iterable_tinystories_matches_tiktoken  PASSED
tests/test_tokenizer.py::test_encode_iterable_memory_usage  PASSED
tests/test_tokenizer.py::test_encode_memory_usage XFAIL (Tokenizer.encode is expected to take more memory than...)

-------------------------------------------------------------------------------------
tests/test_train_bpe.py::test_train_bpe_speed  PASSED
tests/test_train_bpe.py::test_train_bpe  PASSED
tests/test_train_bpe.py::test_train_bpe_special_tokens  PASSED
