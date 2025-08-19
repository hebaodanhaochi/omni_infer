## 3.5k+1k变长集

脚本：
benchmark_var_len.py

涉及配置文件：
./providers.yaml -- 测试环境配置文件
./testcase/*.json -- 测试用例


参数：
providers-path：providers.yaml文件路径，建议保持不变。
dataset-dir：数据集文件路径，建议保持不变。
parallel-num：并发数，一般4P1D选择1538，2P1D选择768。
output-tokens：输出token数，建议保持不变。
growth-rate：增长率，建议保持不变。
rounds：性能测试运行的轮次数，一般先跑1轮预热，这个参数值取1，再跑20轮正式测试，这个参数取20。
base_line_ttft：average ttft指标的基线值，单位是秒（s），根据用例集要求设置，目前所有模型对齐的AVG_TTFT基线为2s。
base_line_tpot：average tpot指标的基线值，单位是秒（s），根据用例集要求设置，目前所有模型对齐的AVG_TTFT基线为50ms，即0.05s。
base_line_qpm: QPM（每分钟查询数）指标的极限值，根据用例集要求设置，目前DeepSeek-R1(INT8)模型和QwQ-32B(BF16)的QPM基线都是410，DeepSeek-R1(BF16)的QPM基线都是69。
flavor：不同规格下的机器个数，计算QPM时会使用。2P1D参数取2，4P1D参数取4，8P1D取8，混布取1。计算的QPM=QPS*60/flavor

建议把脚本的输出写到log文件内，方便查看。
 >  2P1D_PERF_TEST.log  2>&1

使用示例：
2P1D 768并发，20轮性能测试
python benchmark_var_len.py --providers-path ./providers.yaml --dataset-dir ./testcase --parallel-num 768 --prompt-tokens 30002 --output-tokens 1024 --growth-rate 48 --rounds  20  --base_line_ttft 2.0 --base_line_tpot 0.05 --base_line_qpm 410 --flavor 2 >  2P1D_PERF_TEST.log  2>&1

