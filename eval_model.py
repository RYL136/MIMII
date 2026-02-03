import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix
import matplotlib.pyplot as plt

# 1. 加载模型和测试数据
autoencoder = tf.keras.models.load_model("models/ae_mfcc.h5")
X_test = np.load("data/processed/X_test.npy")
y_test = np.load("data/processed/y_test.npy")

# 2. 计算重构误差
X_test_recon = autoencoder.predict(X_test, verbose=0)
mse = np.mean(np.power(X_test - X_test_recon, 2), axis=1)  # 每个样本的MSE误差

# 3. 确定异常阈值
X_test_normal = X_test[y_test == 0]
X_test_normal_recon = autoencoder.predict(X_test_normal, verbose=0)
mse_normal = np.mean(np.power(X_test_normal - X_test_normal_recon, 2), axis=1)
threshold = np.percentile(mse_normal, 95)
print(f"异常检测阈值：{threshold:.6f}")

# 4. 评估核心指标
y_pred = (mse > threshold).astype(int)  
roc_auc = roc_auc_score(y_test, mse)    
precision, recall, _ = precision_recall_curve(y_test, mse)
pr_auc = auc(recall, precision)         

# 混淆矩阵
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
precision_rate = tp/(tp+fp) if (tp+fp)!=0 else 0
recall_rate = tp/(tp+fn) if (tp+fn)!=0 else 0

# 打印评估结果
print("="*50)
print(f"ROC-AUC：{roc_auc:.4f}")
print(f"PR-AUC：{pr_auc:.4f}")
print(f"精确率：{precision_rate:.4f}")
print(f"召回率：{recall_rate:.4f}")
print("混淆矩阵：")
print(cm)
print("="*50)

# 5. 可视化误差分布
plt.figure(figsize=(10, 6))
plt.hist(mse[y_test==0], bins=50, alpha=0.5, label="Normal", density=True)
plt.hist(mse[y_test==1], bins=50, alpha=0.5, label="Abnormal", density=True)
plt.axvline(threshold, color="red", linestyle="--", label=f"Threshold")
plt.title("Reconstruction Error Distribution")
plt.xlabel("MSE Error")
plt.ylabel("Density")
plt.legend()
plt.savefig("error_dist.png")

print("模型评估完成！")
