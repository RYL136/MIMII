import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. 加载MFCC特征
mfcc_data = np.load("data/mfcc_data.npy", mmap_mode="r")
print(f"MFCC特征形状：{mfcc_data.shape}")  # 预期：(22113, 13, 153)

# 2. 从MIMII原始目录提取标签
def get_mimii_labels(raw_dir="/home/renyilin/111/MIMII"):
    """从原始目录结构提取标签：normal=0，abnormal=1"""
    labels = []
    # 遍历MIMII目录层级
    db_levels = ["-6dB", "0dB", "6dB"]
    device_types = ["fan", "pump", "slider", "valve"]
    device_ids = ["id_00", "id_02", "id_04", "id_06"]
    
    for db in db_levels:
        for dev in device_types:
            for dev_id in device_ids:
                # 正常样本路径
                normal_path = os.path.join(raw_dir, "data", db, dev, dev_id, "normal")
                if os.path.exists(normal_path):
                    normal_files = [f for f in os.listdir(normal_path) if f.endswith(".wav")]
                    labels.extend([0]*len(normal_files))  # 0=正常
                # 异常样本路径
                abnormal_path = os.path.join(raw_dir, "data", db, dev, dev_id, "abnormal")
                if os.path.exists(abnormal_path):
                    abnormal_files = [f for f in os.listdir(abnormal_path) if f.endswith(".wav")]
                    labels.extend([1]*len(abnormal_files))  # 1=异常
    return np.array(labels)

# 获取标签并过滤匹配样本数
labels = get_mimii_labels()
assert len(labels) == len(mfcc_data), f"标签数({len(labels)})与特征数({len(mfcc_data)})不匹配！"
print(f"标签分布：正常样本={sum(labels==0)}, 异常样本={sum(labels==1)}")

# 3. 特征标准化
mfcc_flat = mfcc_data.reshape(len(mfcc_data), -1)  
scaler = StandardScaler()
mfcc_scaled = scaler.fit_transform(mfcc_flat)

# 4. 划分训练/测试集（8:2）
X_train, X_test, y_train, y_test = train_test_split(
    mfcc_scaled, labels, test_size=0.2, random_state=42, stratify=labels
)

# 5. 保存预处理后的数据
os.makedirs("data/processed", exist_ok=True)
np.save("data/processed/X_train.npy", X_train)
np.save("data/processed/X_test.npy", X_test)
np.save("data/processed/y_train.npy", y_train)
np.save("data/processed/y_test.npy", y_test)
np.save("data/processed/scaler.npy", scaler)

print("数据预处理完成！")
print(f"训练集：{X_train.shape}, 测试集：{X_test.shape}")
