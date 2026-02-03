基于MIMII音频数据集的异常检测模型训练项目，Docker容器化环境，无需手动配置Python依赖，按步骤执行即可完成全流程。
 
项目结构
MIMII/
├── data/                # 存放MIMII原始音频数据集（需自行放入）
├── data_prep.py
├── gen_data.py
├── gen_mfcc.py
├── train.py
├── Dockerfile
├── .dockerignore
└── README.md 
 
 
环境准备
 本地安装Docker（Windows/Linux/Mac均可），无其他前置依赖。
 快速运行步骤
 
1. 准备数据集
将MIMII原始音频（含 -6dB/0dB/6dB 、 normal/abnormal 目录层级）放入项目根目录的 data/ 文件夹。

2. 构建Docker镜像
 终端cd到项目根目录，执行命令：
 # Linux/Mac
sudo docker build -t mimiiprocess .
 # Windows（无需sudo）
 docker build -t mimiiprocess .

3. 启动Docker容器
 终端执行命令，自动同步本地数据到容器：
 # Linux/Mac
 sudo docker run -it --rm -v $(pwd)/data:/project/data mimiiprocess
# Windows
 docker run -it --rm -v %cd%\data:/project/data mimiiprocess
成功启动后，终端提示符为 root@xxx:/project# 。
 
4. 容器内按顺序执行脚本
 严格按以下顺序输入命令，逐条执行：
 python3 gen_data.py --raw_dir /project
python3 gen_mfcc.py
python3 data_prep.py
python3 train.py
 
运行结果
 脚本执行完成后，本地项目根目录自动生成以下文件/目录，可直接查看使用： 
-  models/ae_mfcc.h5 ：训练好的异常检测模型权重
-  train_loss.png ：模型训练损失曲线
-  data/processed/ ：划分好的训练/测试集数据