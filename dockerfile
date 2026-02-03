FROM python:3.9-slim

# 安装系统依赖（解决librosa/matplotlib的缺失库）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /project

COPY requirements.txt .

# 用国内源安装Python依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 复制你的4个代码文件到/project目录
COPY gen_data.py gen_mfcc.py data_prep.py train.py ./

# 启动容器后进入命令行
CMD ["/bin/bash"]