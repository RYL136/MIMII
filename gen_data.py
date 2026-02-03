import os
import numpy as np
import soundfile as sf
from tqdm import tqdm
import argparse
from pathlib import Path
from numpy.lib.format import open_memmap

def process_mimii_data(raw_data_dir, output_dir, sample_rate=16000, max_duration=5.0, save_single_file=True):
    """
    处理MIMII数据集，输出适配gen_mfcc.py的标准化数据
    - 固定音频时长（5秒），保证MFCC帧长一致
    - 输出单一大文件（gen_mfcc.py直接读取）
    - 统一数据格式为float32，避免维度/类型错误
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    single_file_dir = os.path.join(output_dir, "single_file")
    os.makedirs(single_file_dir, exist_ok=True)

    # 定义MIMII目录层级
    db_levels = ["-6dB", "0dB", "6dB"]
    device_types = ["fan", "pump", "slider", "valve"]
    device_ids = ["id_00", "id_02", "id_04", "id_06", "id-00", "id-02", "id-04", "id-06"]
    status_list = ["abnormal", "normal"]

    # 第一步：收集所有WAV文件
    wav_files = []
    for db in db_levels:
        db_path = os.path.join(raw_data_dir, "data", db)
        if not os.path.exists(db_path):
            print(f"提示：跳过不存在的目录 {db_path}")
            continue
        for dev_type in device_types:
            dev_path = os.path.join(db_path, dev_type)
            if not os.path.exists(dev_path):
                continue
            for dev_id in device_ids:
                id_path = os.path.join(dev_path, dev_id)
                if not os.path.exists(id_path):
                    continue
                for status in status_list:
                    status_path = os.path.join(id_path, status)
                    if not os.path.exists(status_path):
                        continue
                    # 收集所有.wav文件（兼容大小写）
                    for file in os.listdir(status_path):
                        if file.lower().endswith(".wav"):
                            wav_files.append(os.path.join(status_path, file))

    total_files = len(wav_files)
    if total_files == 0:
        print(f"错误：在 {raw_data_dir} 下未找到任何WAV文件！")
        return

    # 第二步：计算固定音频长度
    max_samples = int(max_duration * sample_rate)
    print(f"✅ 找到 {total_files} 个WAV文件，统一处理为 {max_duration} 秒/{max_samples} 采样点")

    # 第三步：初始化单一大文件内存映射
    audio_memmap = None
    if save_single_file:
        audio_single_path = os.path.join(single_file_dir, "data.npy")
        audio_memmap = open_memmap(
            audio_single_path,
            dtype=np.float32,
            mode='w+',
            shape=(total_files, max_samples)
        )

    # 第四步：批量处理音频
    processed_count = 0
    pbar = tqdm(total=total_files, desc="Processing MIMII files")
    for idx, audio_path in enumerate(wav_files):
        try:
            # 1. 读取音频
            data, sr = sf.read(audio_path)
            
            # 2. 标准化处理
            # 立体声转单声道
            if len(data.shape) > 1:
                data = np.mean(data, axis=1)
            # 重采样到目标采样率
            if sr != sample_rate:
                from librosa import resample
                data = resample(data, orig_sr=sr, target_sr=sample_rate)
            # 固定长度（裁剪/补0）
            if len(data) > max_samples:
                data = data[:max_samples]
            else:
                data = np.pad(data, (0, max_samples - len(data)), mode='constant')
            # 归一化到[-1, 1] + 统一数据类型
            data = data / np.max(np.abs(data)) if np.max(np.abs(data)) > 0 else data
            data = data.astype(np.float32)

            # 3. 保存分散文件（可选）
            rel_path = os.path.relpath(audio_path, raw_data_dir)
            file_prefix = rel_path.replace(os.sep, "_").replace(".wav", "").replace(".WAV", "")
            np.save(os.path.join(output_dir, f"{file_prefix}.npy"), data)

            # 4. 写入单一大文件
            if save_single_file:
                audio_memmap[idx] = data

            processed_count += 1
            pbar.update(1)
        except Exception as e:
            print(f"\n处理失败 {audio_path}：{str(e)}")
            continue

    # 第五步：收尾
    pbar.close()
    if save_single_file and processed_count > 0:
        del audio_memmap  # 释放内存映射
        print(f"📁 单一大文件保存至：{single_file_dir}/data.npy")

    print(f"\n处理完成！成功处理 {processed_count}/{total_files} 个文件")
    print(f"📁 分散文件保存至：{output_dir}")
    print("processed data and label")

def main():
    parser = argparse.ArgumentParser(description="Process MIMII dataset for gen_mfcc.py")
    parser.add_argument("--raw_dir", type=str, required=True, help="MIMII root dir (contains data folder)")
    parser.add_argument("--output_dir", type=str, default="./processed_data", help="Output dir for processed data")
    parser.add_argument("--sample_rate", type=int, default=16000, help="Target sample rate")
    parser.add_argument("--max_duration", type=float, default=5.0, help="Fixed audio duration (seconds)")
    parser.add_argument("--save_single_file", action="store_true", default=True, help="Save single big file")

    args = parser.parse_args()
    process_mimii_data(
        raw_data_dir=args.raw_dir,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        max_duration=args.max_duration,
        save_single_file=args.save_single_file
    )

if __name__ == "__main__":
    main()
