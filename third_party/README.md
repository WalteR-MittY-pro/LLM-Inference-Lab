# 第三方源码

## Nano-vLLM

[Day 08](../course/day-08/README.md) 使用 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 的源码快照，原始提交为 `bb823b3e06983d71485a8e1f23715ebd87d98ef8`，保留上游 [MIT 许可证](nano-vllm/LICENSE)。

从 [example.py](nano-vllm/example.py) 的 `LLM(...)` 开始走读，沿 [LLMEngine.step()](nano-vllm/nanovllm/engine/llm_engine.py) 依次查看 [调度器](nano-vllm/nanovllm/engine/scheduler.py)、[块管理器](nano-vllm/nanovllm/engine/block_manager.py) 和 [模型执行器](nano-vllm/nanovllm/engine/model_runner.py)。
