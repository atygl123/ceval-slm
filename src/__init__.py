"""C-Eval 小语言模型评测框架。

模块职责：
    config      读 YAML 实验配置
    data        读 C-Eval CSV、拼提示词、构造子集
    parser_v1   答案提取规则（冻结，不得为提分而修改）
    infer       模型加载、批量生成、计时与显存统计
    score       聚合指标（总体/分学科准确率、格式有效率、截断率）
    run         单实验入口
    smoke_test  10 题冒烟测试，标定单题耗时与显存
"""

__version__ = "0.1.0"
