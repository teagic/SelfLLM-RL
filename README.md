# SelfLLM-R1-思维链蒸馏与GRPO强化学习

参考 DeepSeek-R1 训练范式，通过知识蒸馏 +  GRPO 强化学习两阶段训练，赋予 0.1B 中文模型 Chain-of-Thought 推理能力。蒸馏阶段使用 DeepSeek-R1 蒸馏的中文数据完成慢思考 SFT，GRPO 阶段从零搭建强化学习 infra 并基于 LLM-as-Judge 奖励信号持续优化。


# 基础组件：

（1）GRPO数据集：
-  GRPO的数据集格式为jsonl，是类似于SFT阶段benchmark的简单问答数据，共计200条   ：GRPO_train.jsonl

- grpo_dataset.py，用于从jsonl中加载grpo数据

（2）思维链蒸馏：
- 下载思维链数据和sft模型

  - modelscope download --dataset Harris/SpongeBobPRO  thinking_distill.jsonl sft_768.pth  --local_dir ./

继续用sft代码进行训练  
- 修改--from_weight为sft模型权重
- 修改--enable_eval为false，sft的评估方式不适用于慢思考模型
- 和sft相同，直接用eval.py进行评估即可

  - 修改模型路径为训练好的.pth文件

（3）GRPO奖励策略：
- 第一阶段：格式检查（要求回复严格匹配正则 格式不合格直接 reward = 0，不进入下一阶段。
- 第二阶段：LLM-as-Judge 评分格式合格后，提取思考特征之后的内容作为答案，调用 DeepSeek API 从三个维度进行二值评分（0/1）：

# 流程：
- 下载数据&预训练模型基座到当前目录
  - modelscope download --dataset Harris/SpongeBobPRO  thinking_distill_768.pth  --local_dir ./
- GRPO训练代码： train_grpo.py

- 推理代码：eval.py



