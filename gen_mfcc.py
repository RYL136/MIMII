import os
import psutil
import numpy as np
from tqdm import tqdm
import librosa  # 改用稳定的librosa，替代audioflux
from joblib import Parallel, delayed
from numpy.lib.format import open_memmap

if __name__ == '__main__':
    source_path = 'processed_data/single_file/data.npy'
    mfcc_output_path = 'data/mfcc_data.npy'
    sample_rate = 16000
    n_mfcc = 13
    target_frames = 153  
    hop_length = 512      

    if not os.path.exists(source_path):
        print(f"错误：找不到输入文件 {source_path}！")
        print("请先运行：python gen_data.py --raw_dir '/home/renyilin/111/MIMII'")
        exit(1)

    # 加载音频数据
    source = np.load(source_path, mmap_mode='r')
    total_files = source.shape[0]
    print(f"加载音频数据成功，共 {total_files} 个样本，形状：{source.shape}")

    os.makedirs(os.path.dirname(mfcc_output_path), exist_ok=True)
    data = open_memmap(
        mfcc_output_path,
        dtype=np.float32,
        mode='w+',
        shape=(total_files, n_mfcc, target_frames)
    )

    def extract_mfcc(i):
        try:
            # 使用librosa提取MFCC
            mfcc_arr = librosa.feature.mfcc(
                y=source[i],
                sr=sample_rate,
                n_mfcc=n_mfcc,
                hop_length=hop_length,
                n_fft=1024,
                window='hann'
            )
            # 统一帧长度，确保所有样本维度一致
            if mfcc_arr.shape[1] < target_frames:
                pad_width = target_frames - mfcc_arr.shape[1]
                mfcc_arr = np.pad(mfcc_arr, ((0,0), (0,pad_width)), mode='constant')
            elif mfcc_arr.shape[1] > target_frames:
                mfcc_arr = mfcc_arr[:, :target_frames]
            data[i] = mfcc_arr
            return True
        except Exception as e:
            print(f"\n提取MFCC失败（样本{i}）：{str(e)}")
            return False

    cpu_count = psutil.cpu_count(logical=True)
    print(f"💻 使用 {cpu_count} 个CPU核心并行提取MFCC...")
    
    # 并行处理
    results = Parallel(n_jobs=cpu_count, verbose=0)(
        delayed(extract_mfcc)(i) for i in tqdm(range(total_files), desc="Extracting MFCC")
    )

    success_count = sum(results)
    del data  
    del source  

    print(f"\nMFCC提取完成！")
    print(f"成功处理：{success_count}/{total_files} 个样本")
    print(f"输出文件：{mfcc_output_path}（形状：({total_files}, {n_mfcc}, {target_frames})）")
    print("processed mfcc data")
